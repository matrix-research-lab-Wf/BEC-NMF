function prediction = bec_decode(H,Y,labeled)
B = max(H(~labeled,:),1e-8); B = bsxfun(@rdivide,B,max(max(B,[],2),1e-8)); B = B.^3;
prior = sum(Y(labeled,:),1)/sum(labeled);
for t = 1:40
    B = bsxfun(@rdivide,B,max(sum(B,1),1e-8));
    B = bsxfun(@times,B,prior);
    B = bsxfun(@rdivide,B,max(sum(B,2),1e-8));
end
[~,prediction] = max(B,[],2);
end
