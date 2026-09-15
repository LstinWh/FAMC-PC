addpath("datasets/", "tools/", "Ref_functions/");

load COIL20.mat
for i = 1:size(X,2)
    X{i} = X{i}';
end
[X,Y] = sort_dataset(X,Y'); %给乱序标签排序

X = X{1}';
k =72 ;
SS = mi_row_compare(X, k)

function sorted_indices = mi_row_compare(X, k, bins)
% 功能: 计算指定行与数据集中其他行之间的互信息，并排序
% 输入:
%   X    - 数据矩阵，每行是一个样本向量，大小为 n x d (n:样本数, d:特征数)
%   k    - 指定行的索引（1 <= k <= n）
%   bins - 离散化时的分箱数量（可选，默认值为10）
% 输出:
%   sorted_indices - 按互信息值降序排列的33333其他行索引（不包括指定行自身）

    if nargin < 3
        bins = 10; % 默认分箱数
    end
    
    n = size(X, 1);
    if k < 1 || k > n
        error('行索引 k 超出范围');
    end
    
    % 提取指定行向量
    v = X(k, :);
    
    % 初始化互信息值数组，自身设置为负无穷以便后续排除
    mi_values = -inf(n, 1);
    
    % 计算指定行与每一行的互信息
    for i = 1:n
        if i == k
            continue; % 跳过自身
        else
            % 将两个行向量作为输入计算互信息
            mi_values(i) = calc_MI(v, X(i, :), bins);
        end
    end
    
    % 排序互信息值（降序）
    [~, sorted_indices] = sort(mi_values, 'descend');
    % 移除自身索引（值为-inf的位置）
    sorted_indices = sorted_indices(sorted_indices ~= k);
end

function MI = calc_MI(X, Y, bins)
% 功能: 计算两个向量之间的互信息（基于直方图分箱法）
% 输入:
%   X, Y - 输入向量（大小应一致）
%   bins - 分箱数量
% 输出:
%   MI   - 互信息值

    % 将输入向量转换为列向量并确保长度一致
    X = X(:);
    Y = Y(:);
    
    if length(X) ~= length(Y)
        error('输入向量长度必须一致');
    end
    
    % 使用 histcounts2 计算联合直方图[7](@ref)
    [HXY, ~, ~] = histcounts2(X, Y, bins, 'Normalization', 'probability');
    HXY = HXY + eps; % 避免零值[7](@ref)
    
    % 计算边缘分布
    HX = sum(HXY, 2); % X的边缘分布
    HY = sum(HXY, 1); % Y的边缘分布
    
    % 计算互信息[6,7](@ref)
    MI = 0;
    for i = 1:size(HXY, 1)
        for j = 1:size(HXY, 2)
            if HXY(i, j) > 0
                MI = MI + HXY(i, j) * log2(HXY(i, j) / (HX(i) * HY(j)));
            end
        end
    end
end