function [prediction,H,W,model] = main(name,seed,dataDir)
% Return predictions in the order of the unlabeled rows of fea.
root=fileparts(mfilename('fullpath'));
if nargin<1, name='COIL20'; end
if nargin<2, seed=20260627; end
if nargin<3, dataDir=fullfile(root,'data'); end
assert(isscalar(seed) && ismember(seed,20260627:20260646));
a=load(fullfile(dataDir,[name '.mat']),'fea','gnd');
[~,~,y]=unique(a.gnd(:)); n=numel(y); c=max(y);
X=max(double(a.fea),0);
assert(size(X,1)==n && all(isfinite(X(:))));
X=X./max(sqrt(sum(X.^2,2)),1e-8);
m=dlmread(fullfile(root,'splits',[name '.csv']),',');
assert(isequal(size(m),[n 20]));
L=logical(m(:,seed-20260626)); idx=find(L);
Y=full(sparse(idx,y(idx),1,n,c));
assert(all(sum(Y,1)==ceil(accumarray(y,1,[c 1])'/10)),'Check the dataset order.');
obs=zeros(n,1); obs(L)=y(L);
alias=name;
if strcmp(name,'PIE'), alias='CMU_PIE_fac'; end
if strcmp(name,'MNIST'), alias='MNIST_Han'; end
graphs=bec_graph_pool_r2019a(X,alias);
[H,W,model]=bec_nmf_r2019a(X,graphs,Y,obs,L,45);
prediction=bec_decode(H,Y,L);
end
