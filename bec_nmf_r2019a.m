function [H,W,model] = bec_nmf_r2019a(X,graphs,Y,y,labeled,maxIter,mode)
%BEC_NMF_R2019A Complete evidence fusion, propagation and NMF core.
% X        n-by-d nonnegative, row-normalized data matrix.
% graphs   cell array of n-by-n row-stochastic candidate graphs.
% Y        n-by-c one-hot matrix on labeled rows and zero elsewhere.
% y        n-by-1 class indices in 1:c (used only on labeled rows).
% labeled  n-by-1 logical mask.
% maxIter  number of NMF iterations (default 45).
%
% Dataset-specific image transforms and kNN graph construction are kept
% outside this function. This function implements every learned BEC stage.

if nargin < 6, maxIter = 45; end
if nargin < 7, mode='standard'; end
if ~iscell(graphs) || isempty(graphs), error('BEC:Graphs','graphs must be a nonempty cell array.'); end
[n,~] = size(X); c = size(Y,2); y = y(:); labeled = logical(labeled(:));
if size(Y,1) ~= n || numel(y) ~= n || numel(labeled) ~= n
    error('BEC:Shape','X, Y, y and labeled have incompatible sizes.');
end
for j = 1:numel(graphs)
    if ~isequal(size(graphs{j}),[n n]), error('BEC:GraphShape','Candidate graph has wrong shape.'); end
end

tau = 14; evidenceIter = 28; finalIter = 100;
counts = zeros(c,1);
for k = 1:c, counts(k) = sum(labeled & y == k); end

% Frozen ascending-index cyclic folds.
fold = -ones(n,1);
for k = 1:c
    idx = find(labeled & y == k);
    if numel(idx) > 1, fold(idx) = mod((0:numel(idx)-1)',3); end
end

% Forward held-out evidence on the original (multiplicity-preserving) pool.
mF = numel(graphs); qF = zeros(mF,1);
if min(counts) >= 2
    for j = 1:mF
        vals = zeros(0,1);
        for f = 0:2
            hold = labeled & fold == f; train = labeled & ~hold;
            if any(hold)
                P = bec_prop(graphs{j},Y,train,evidenceIter);
                vals = [vals; bec_margin(P,y,find(hold))]; %#ok<AGROW>
            end
        end
        if ~isempty(vals), qF(j) = mean(vals); end
    end
end
betaF = bec_softmax(tau*qF);
GF = bec_mix(graphs,betaF);

% The return branch removes exact duplicate candidates.
[returnGraphs,returnMap] = bec_quotient(graphs);
mR = numel(returnGraphs);
qNode = zeros(mR,sum(labeled)); rNode = zeros(mR,sum(labeled));
eta = 0;

if min(counts) < 2
    % Exact low-label fallback, including graph and posterior identity.
    GR = GF; betaR = betaF; qR = qF; returnMap = (1:mF)';
else
    labeledIdx = find(labeled);
    for j = 1:mR
        G = returnGraphs{j};
        for f = 0:2
            hold = labeled & fold == f; train = labeled & ~hold;
            P = bec_prop(G,Y,train,evidenceIter); jj = find(hold);
            [~,pos] = ismember(jj,labeledIdx);
            qNode(j,pos) = bec_margin(P,y,jj)';
            if strcmp(mode,'crossfit') && ~isempty(jj)
                % Use only original unlabeled intermediates, with the entire
                % held-out fold excluded from the clamped propagation seeds.
                B = G(jj,~labeled)*P(~labeled,:);
                B = bsxfun(@rdivide,B,max(sum(B,2),realmin('double')));
                rNode(j,pos) = bec_margin(B,y(jj),(1:numel(jj))')';
            end
        end
        if strcmp(mode,'crossfit'), continue; end
        P = bec_prop(G,Y,labeled,evidenceIter);
        B = G(labeled,~labeled)*P(~labeled,:);
        B = bsxfun(@rdivide,B,max(sum(B,2),realmin('double')));
        rNode(j,:) = bec_margin(B,y(labeled),(1:numel(labeledIdx))')';
    end
    q = mean(qNode,2); r = mean(rNode,2);
    scale = max(std(q,1),1e-12)/max(std(r,1),1e-12);
    qc = bsxfun(@minus,qNode,mean(qNode,2));
    rc = scale*bsxfun(@minus,rNode,mean(rNode,2));
    vq = mean(qc(:).^2); vr = mean(rc(:).^2); covQR = mean(qc(:).*rc(:));
    eta = min(max((vq-covQR)/max(vq+vr-2*covQR,1e-12),0),min(1,2/min(counts)));
    score = mean(q) + (1-eta)*(q-mean(q)) + eta*scale*(r-mean(r));
    qR = score; betaR = bec_softmax(tau*score);
    GR = bec_mix(returnGraphs,betaR);
end

PF = bec_prop(GF,Y,labeled,finalIter);
PR = bec_prop(GR,Y,labeled,finalIter);
if strcmp(mode,'kkt')
    [H,W,alpha,obj,residual] = bec_factorize(X,PF,PR,Y,labeled,maxIter);
else
    [H,W,alpha,obj] = bec_factorize(X,PF,PR,Y,labeled,maxIter);
end

model = struct('GF',GF,'GR',GR,'PF',PF,'PR',PR,'qF',qF,'betaF',betaF, ...
    'qR',qR,'betaR',betaR,'eta',eta,'returnMap',returnMap, ...
    'alpha',alpha,'objective',obj,'fold',fold,'classCounts',counts);
if strcmp(mode,'kkt'), model.residual=residual; end
end

function P = bec_prop(G,Y,mask,T)
c = size(Y,2); P = ones(size(Y))/c; P(mask,:) = Y(mask,:);
for t = 1:T
    P = G*P;
    P = bsxfun(@rdivide,P,max(sum(P,2),realmin('double')));
    P(mask,:) = Y(mask,:);
end
end

function z = bec_margin(P,y,idx)
idx = idx(:); yy = y(idx); P = P(idx,:); rows = (1:numel(idx))';
trueValue = P(sub2ind(size(P),rows,yy)); Q = P;
Q(sub2ind(size(Q),rows,yy)) = -Inf;
z = trueValue-max(Q,[],2);
end

function b = bec_softmax(z)
z = z-max(z); b = exp(z); b = b/sum(b);
end

function G = bec_mix(graphs,beta)
G = sparse(size(graphs{1},1),size(graphs{1},2));
for j = 1:numel(graphs), G = G+beta(j)*graphs{j}; end
end

function [out,map] = bec_quotient(graphs)
out = cell(0,1); map = zeros(numel(graphs),1);
for j = 1:numel(graphs)
    found = 0;
    for k = 1:numel(out)
        if nnz(graphs{j}-out{k}) == 0, found = k; break; end
    end
    if found == 0, out{end+1,1} = graphs{j}; found = numel(out); end %#ok<AGROW>
    map(j) = found;
end
end

function [H,W,alpha,obj,residual] = bec_factorize(X,Pm,Pr,Y,labeled,maxIter)
%BEC_FACTORIZE Dual-propagation consensus NMF update (MATLAB R2019a).
% X: n-by-d nonnegative data; Pm,Pr: n-by-c propagation posteriors.
% Y: n-by-c one-hot label matrix; labeled: logical n-by-1 mask.
% The numerical floor is only a division safeguard; it is not a model term.

if nargin < 6, maxIter = 45; end
P = 0.5*(Pm+Pr);
H = max(P,1e-3); H(labeled,:) = Y(labeled,:);
floorValue = realmin('double');
W = max((H'*X)./max(sum(H,1)'*ones(1,size(X,2)),floorValue),floorValue);
S = sort(P,2,'ascend');
alpha = mean(0.6 + 8*(S(:,end)-S(:,end-1)));
obj = zeros(maxIter,1);
if nargout>4, residual=zeros(maxIter,1); end

for it = 1:maxIter
    W = W.*((H'*X)./max((H'*H)*W,floorValue));
    numerator = X*W' + 0.5*alpha*(Pm+Pr);
    denominator = H*(W*W') + alpha*H;
    H = H.*(numerator./max(denominator,floorValue));
    H(labeled,:) = Y(labeled,:);
    R = X-H*W; Em = H-Pm; Er = H-Pr;
    obj(it) = 0.5*sum(R(:).^2) + 0.25*alpha*...
        (sum(Em(:).^2)+sum(Er(:).^2));
    if nargout>4
        gradW = -H'*R;
        gradH = -R*W' + alpha*(H-P);
        gradH(labeled,:) = 0;
        residual(it) = hypot(norm(min(W,gradW),'fro'),norm(min(H,gradH),'fro'));
    end
end
end

