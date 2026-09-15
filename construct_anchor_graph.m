%% NMI锚点图构建函数（改进版 - 使用NMI替代MI）
function [anchor_graphs, anchor_index, full_w] = construct_anchor_graph(...
    X1, S, num_related_points)
% 基于NMI构造锚点图（使用归一化互信息）
% 输入参数:
%   X1                   - 候选锚点索引向量
%   S                    - 多视图数据，cell数组 N x V，每个元素是样本特征
%   num_related_points   - 每个锚点关联的相关点数量
% 输出:
%   anchor_graphs        - 每个视图的锚点图，cell数组 V x 1
%   selected_anchors     - 选中的锚点索引
    N = size(S, 1);  % 样本数
    V = size(S, 2);  % 视图数
    K = length(X1);  % 候选锚点数
    
    fprintf('构建参数: %d个候选锚点, %d个相关点/锚点\n', K, num_related_points);
    
    % 初始化输出
    anchor_graphs = cell(V, 1);
    full_w = cell(V,1);
    nmi_scores = zeros(K, V); % 每个视图的NMI得分
    
    % 为每个视图单独构建锚点图
    for v = 1:V
        fprintf('处理视图%d/%d...\n', v, V);
        
        % 提取当前视图数据并转换为矩阵
        view_data = zeros(N, length(S{1, v}));
        for i = 1:N
            view_data(i, :) = S{i, v}(:);
        end
        
        % 为每个候选锚点计算平均NMI得分
        for i = 1:K
            anchor_idx = X1(i);
            % 计算当前锚点与数据集的平均NMI
            %nmi_values(: , i) = calculate_anchor_nmi_scores(view_data, anchor_idx);
            %nmi_values(:,i) =calculate_anchor_cosine_similarity(view_data, anchor_idx);
            nmi_values(: , i)  = calculate_anchor_pearson_correlation(view_data, anchor_idx);
            
            [sorted_scores, sort_idx] = sort(nmi_values, 'descend'); 
            %nmi_scores(i, v) = mean(nmi_values(nmi_values > -inf));
        end
        anchor_index{v} = sort_idx(1:num_related_points+1, :);
        
        % 初始化锚点图（全0）
        G = zeros(N, length(X1));

        % 根据关联矩阵A设置锚点图
        for j = 1:length(X1)
            for i = 1:size(anchor_index{v}, 1)
                sample_idx = anchor_index{v}(i, j);
                if sample_idx >= 1 && sample_idx <= N
                    G(sample_idx, j) = 1;
                else
                    warning('样本索引 %d 超出范围 [1, %d]，已跳过。', sample_idx, N);
                end
            end
        end
        anchor_graphs{v} = sparse(G);
        full_w{v} = sparse(G)*sparse(G)';
    end
end

%% NMI比较函数
function sorted_indices = nmi_row_compare(X, k)
% 功能: 计算指定行与数据集中其他行之间的归一化互信息，并排序
% 输入:
%   X - 数据矩阵，每行是一个样本向量，大小为 n x d
%   k - 指定行的索引（1 <= k <= n）
% 输出:
%   sorted_indices - 按NMI值降序排列的其他行索引

    n = size(X, 1);
    if k < 1 || k > n
        error('行索引 k 超出范围');
    end
    
    % 提取指定行向量
    v = X(k, :);
    
    % 初始化NMI值数组，自身设置为负无穷
    nmi_values = -inf(n, 1);
    
    % 计算指定行与每一行的NMI
    for i = 1:n
        if i == k
            continue; % 跳过自身
        else
            nmi_values(i) = calc_NMI(v, X(i, :));
        end
    end
    
    % 排序NMI值（降序）
    [~, sorted_indices] = sort(nmi_values, 'descend');
    % 移除自身索引
    sorted_indices = sorted_indices(sorted_indices ~= k);
end

%% NMI计算函数（使用离散化方法）
function nmi = calc_NMI(X, Y)
% 功能: 计算两个连续向量之间的归一化互信息
% 输入:
%   X, Y - 输入向量（大小应一致）
% 输出:
%   nmi  - 归一化互信息值 [0, 1]

    % 将输入向量转换为列向量并确保长度一致
    X = X(:);
    Y = Y(:);
    
    if length(X) ~= length(Y)
        error('输入向量长度必须一致');
    end
    
    % 使用分位数方法将连续变量离散化为标签
    % 这里使用10分位数进行离散化
    num_bins = 10;
    X_discrete = discretize(X, num_bins);
    Y_discrete = discretize(Y, num_bins);
    
    % 处理可能的NaN值（边界情况）
    X_discrete(isnan(X_discrete)) = num_bins;
    Y_discrete(isnan(Y_discrete)) = num_bins;
    
    % 计算归一化互信息
    % 使用MATLAB内置函数或手动计算
    nmi = calculate_nmi_manual(X_discrete, Y_discrete);
end

%% 手动计算NMI
function nmi = calculate_nmi_manual(X, Y)
% 手动计算归一化互信息
% 输入: X, Y 为离散化后的标签向量
% 输出: nmi 归一化互信息值

    % 计算联合概率分布
    [HXY, ~, ~] = histcounts2(X, Y, 'Normalization', 'probability');
    HXY = HXY + eps; % 避免零值
    
    % 计算边缘分布
    HX = sum(HXY, 2); % X的边缘分布
    HY = sum(HXY, 1); % Y的边缘分布
    
    % 计算互信息MI
    MI = 0;
    for i = 1:size(HXY, 1)
        for j = 1:size(HXY, 2)
            if HXY(i, j) > 0
                MI = MI + HXY(i, j) * log2(HXY(i, j) / (HX(i) * HY(j)));
            end
        end
    end
    
    % 计算熵
    HX_entropy = -sum(HX(HX > 0) .* log2(HX(HX > 0)));
    HY_entropy = -sum(HY(HY > 0) .* log2(HY(HY > 0)));
    
    % 归一化互信息（使用算术平均）
    if HX_entropy + HY_entropy > 0
        nmi = 2 * MI / (HX_entropy + HY_entropy);
    else
        nmi = 0;
    end
end

%% 辅助函数：计算锚点与所有样本的NMI得分
function nmi_scores = calculate_anchor_nmi_scores(data, anchor_idx)
% 计算锚点与所有样本的NMI得分
    n = size(data, 1);
    nmi_scores = -inf(n, 1);
    anchor_vec = data(anchor_idx, :);
    
    for i = 1:n
        if i == anchor_idx
            continue;
        end
        nmi_scores(i) = calc_NMI(anchor_vec, data(i, :));
    end
end


function cosine_scores = calculate_anchor_cosine_similarity(data, anchor_idx)
% 计算锚点与所有样本的余弦相似度得分
    n = size(data, 1);
    cosine_scores = zeros(n, 1); % 初始化为0，而不是-inf
    anchor_vec = data(anchor_idx, :);
    
    % 计算锚点向量的模长
    norm_anchor = norm(anchor_vec);
    
    % 如果锚点向量是零向量，直接返回0（避免除以零）
    if norm_anchor == 0
        warning('锚点向量是零向量，无法计算余弦相似度');
        return;
    end
    
    for i = 1:n
        if i == anchor_idx
            cosine_scores(i) = 1; % 自身与自身的余弦相似度为1
            continue;
        end
        
        current_vec = data(i, :);
        norm_current = norm(current_vec);
        
        % 检查当前向量是否为零向量
        if norm_current == 0
            cosine_scores(i) = 0; % 零向量与任何向量的余弦相似度定义为0
        else
            % 计算余弦相似度：点积除以模长的乘积[1,6,9](@ref)
            dot_product = dot(anchor_vec, current_vec);
            cosine_scores(i) = dot_product / (norm_anchor * norm_current);
        end
    end
end


function pearson_scores = calculate_anchor_pearson_correlation(data, anchor_idx)
% 计算锚点与所有样本的皮尔逊相关系数得分
% 输入:
%   data: 数据矩阵 (n x d)，每行是一个样本，每列是一个特征
%   anchor_idx: 锚点样本的索引
% 输出:
%   pearson_scores: 每个样本与锚点的皮尔逊相关系数得分 (n x 1)

    n = size(data, 1);
    pearson_scores = zeros(n, 1);
    
    % 提取锚点向量
    anchor_vec = data(anchor_idx, :);
    
    % 方法1: 使用MATLAB内置的corr函数（推荐）
    for i = 1:n
        if i == anchor_idx
            pearson_scores(i) = 1; % 自身与自身的皮尔逊相关系数为1
        else
            % 计算当前样本向量与锚点向量的皮尔逊相关系数[1,4](@ref)
            current_vec = data(i, :);
            r = corr(anchor_vec', current_vec');
            pearson_scores(i) = r;
        end
    end
    
    % 方法2: 手动计算皮尔逊相关系数（备选方案）
    % pearson_scores = manual_pearson_calculation(data, anchor_idx);
end