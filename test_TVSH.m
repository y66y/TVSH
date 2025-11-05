clc;
clear;
close all;



% 加载数据 X,Label_GT

maxIter=100;
[D, N]=size(X);
num_motion=length(unique(Label_GT));

lambda1=0.1;
lambda2=0.1;
lambda3=0.1;

[Q, Z] = TVSH(X,G,num_motion, lambda1, lambda2, lambda3,maxIter);

Label_pred = zeros(N, 1);

for i = 1:N
    [~, Label_pred(i)] = max(Q(i,:));
end
subplot(1,3,3)
imagesc(Label_pred)
