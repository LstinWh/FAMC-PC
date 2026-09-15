clear 
clc
clear all
addpath("datasets/","tools/")
%% ALOI          l = 100, k = 8  acc = 97   日常物品
%% BBCSports     l = 50,  k = 9  acc = 98   新闻文章  文本   收敛
%% HW2sources    l = 200, k = 9  acc = 95
%% Handwritten   l = 200, k = 9  acc = 99   手写     图片
%% COIL20        l = 140, k = 3                      图片
%% BBCnews       l = 70,  k = 9  acc = 93         文本
%% Caltech1017   l = 140, k = 10 acc = 83
%% MNIST         l = 200, k = 10 acc = 91    手写  
%% 20Newsgroups  l = 50,  k = 6  acc = 93     
load COIL20.mat
%运行 Reuters 的设置
% for i =1:size(Y,1)
%     Y(i) = Y(i)+1;
% end
%运行 Reuters 的设置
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
ACC_result = zeros(1,6);
k_iter = 0;
%view_num = 3;
tic
for k = [3]  % 近邻遍历
    avg_acc = 0;
    avg_nmi = 0;
    avg_purity = 0;
    k_iter = k_iter + 1;
    %for xx1 = 1:5   % 运行5次，计算平均值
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
    end
    
    V_star = zeros(n-l,C);
    gndnew = gnditer(l+1:end,:);
    for i =1:view_num
        Vnew=V{i}(l+1:end,:);
        V_star = V_star + Vnew;
    end
    V_star = V_star / view_num;
    V_star = NormalizeFea(V_star);
    accuracy = eval_clustering_accuracy(V_star',gndnew,C,50)
%     avg_acc = avg_acc + accuracy.acc;
%     avg_nmi = avg_nmi + accuracy.nmi;
%     avg_purity = avg_purity + accuracy.purity;
%     toc
%    end
%     ACC_result(k_iter) = avg_acc / 5;
%     avg_acc = avg_acc / 5;
%     avg_nmi = avg_nmi / 5;
%     avg_purity = avg_purity / 5;
%     disp("Avg_acc:" + avg_acc);
%     disp("Avg_nmi:" + avg_nmi);
%     disp("Avg_purity:" + avg_purity);
    
    %显示聚类效果
%     Vs = 0;
%     for i = 1:view_num
%         Vs = Vs + V{i};
%     end
%     Vs = Vs ./view_num;
%     X = Vs';
%     X = NormalizeFea(X);
%     X = X';
%     Y1 = tsne(X);                  % 得到的矩阵为Nx2，N为N个样本，Y矩阵为320x2
%     colors = jet(length(unique(gnditer)));
%     gscatter(Y1(:,1), Y1(:,2),gnditer,colors);% 若无label输入，则画出的图没有色彩区分
end


