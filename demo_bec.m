% BEC-NMF smoke test on synthetic 8-by-8 images.
% Optdigits selects the image dimensions only.
i = (1:36)';
y = mod(i-1,3)+1;
X = 0.12 + 0.08*cos(i*(1:64)) + double(y == (1+mod(0:63,3)));
X = X ./ sqrt(sum(X.^2,2));
labeled = i <= 12;
Y = full(sparse(i(labeled),y(labeled),1,36,3));
y(~labeled) = 0;
graphs = bec_graph_pool_r2019a(X,'Optdigits');
[H,W,model] = bec_nmf_r2019a(X,graphs,Y,y,labeled);
prediction = bec_decode(H,Y,labeled);
assert(isequal(H(labeled,:),Y(labeled,:)));
assert(all(isfinite(H(:))) && all(isfinite(W(:))));
assert(all(H(:)>=0) && all(W(:)>=0));
assert(abs(sum(model.betaF)-1)<1e-8 && numel(prediction)==24);
disp('BEC-NMF smoke test passed.');
disp(prediction');

