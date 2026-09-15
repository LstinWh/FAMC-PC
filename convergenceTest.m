clear 
clc
clear all
addpath("datasets/","tools/")
%% COIL20        l = 140, k = 3  
%% ALOI          l = 100, k = 9 
%% MNIST         l = 200, k = 11
%% Handwritten1  l = 200, k = 11
%% BBCnews       l = 70,  k = 11
%% BBCSports     l = 50,  k = 11
%% 20Newsgroups  l = 50,  k = 7
%% MSRC-v1       l = 21,  k = 13
%% Caltech1017   l = 140, k = 11
load Caltech1017.mat
%运行 Handwritten 的设置
% for i =1:size(data,2)
%     X{i} = data{i}';
% end
% Y = truelabel{1};
%运行HW2sources的设置
for i =1:size(X,2)
    X{i} = X{i}';
end
[X,Y] = sort_dataset(X,Y'); %给乱序标签排序
Y = Y';
for i =1:size(X,2)
    X{i} = X{i}';
end
view_num = size(X,2);     % 视图个数
for i = 1:view_num
    X{i} = NormalizeFea(X{i})';
end
gnd = Y;
C = length(unique(gnd));  % 簇的个数
n = size(X{1},2);       % 样本个数
l = 140;          % 已标签的个数
%view_num = 3;
tic
convergence = zeros(1,100);
for k = [11]  % 近邻遍历
    for i = 1: view_num
        [Xiter{i},gnditer]=my_randperm(X{i},gnd,C,n,l);
        P_old_a=zeros(l,C);    
        for ss=1:C                 
            for cc=1:l          
                if gnditer(cc,1)==ss 
                    P_old_a(cc,ss)=1;
                end
            end
        end   
        options = [];
        options.Metric = 'Euclidean';
        options.NeighborMode = 'KNN';
        options.k = k;
        options.WeightMode = 'Binary';
        W{i} = constructW(Xiter{i}',options);
        W{i} = refineW(W{i},l,C);
        H{i} = abs(rand(n,C)); 
        H{i}(1:l,:) = P_old_a; 
        B{i} = abs(rand(n,l));
        B{i} = refineW(B{i},l,C);
    end
    F = P_old_a;
    for iter = 1:100
        for i = 1:view_num
            H{i} = H{i}.*(W{i}*B{i}*F)./(H{i}*F'*B{i}'*B{i}*F+eps);
            B{i} = B{i}.*(W{i}'*H{i}*F')./(B{i}*F*H{i}'*H{i}*F'+eps);  
            V{i} = B{i}*F;
        end
        fprintf("%f\n",sum(sum((W{i}-H{i}*(B{i}*F)').^2)));
        convergence(iter) = sum(sum((W{i}-H{i}*(B{i}*F)').^2));
    end
    xlswrite('Convergence.xlsx',convergence)
    V_star = zeros(n-l,C);
    gndnew = gnditer(l+1:end,:);
    for i =1:view_num
        Vnew=V{i}(l+1:end,:);
        V_star = V_star + Vnew;
    end
    V_star = V_star / view_num;
    V_star = NormalizeFea(V_star);
    accuracy = eval_clustering_accuracy(V_star',gndnew,C,50)
end


