clear; clc; close all;
addpath("datasets/", "tools/", "Ref_functions/");

load('COIL20.mat'); % 请确保文件路径正确

%% 1:  构造S数据结构
rows = size(X{1}, 1);
num_views = size(X, 2);
S = cell(rows, 3);
c = length(unique(Y));
% 获取所有唯一的类别标签
%unique_labels = unique(Y);
%c = length(unique_labels);

for i = 1:rows
    for j = 1:3
        S{i, j} = X{j}(i, :)';
    end
end

%% 2: 从每个类别中随机选择一个样本作为候选锚点

fprintf('\n=== 从每个类别随机选择锚点 ===\n');
samples_per_class = 1;  % 每类选1个
anchor_indices = select_anchors_per_class(Y, samples_per_class);

%% 3. 设置参数并构建锚点图
fprintf('\n3. 构建NMI锚点图...\n');
num_anchors_per_class = 1;   % 每类锚点数
num_related_points = ceil(rows/c/10);     % 每个锚点的相关点数

% 调用NMI锚点图构建函数
[anchor_graphs, selected_anchors] = construct_anchor_graph(...
    anchor_indices, S, num_related_points);

fprintf('\n4. 结果可视化...\n');

% 4.1 显示各视图锚点图信息
figure('Position', [100, 100, 1200, 800]);
for v = 1:num_views
    subplot(2, 2, v);
    graph_data = full(anchor_graphs{v});
    imagesc(graph_data);
    title(sprintf('视图%d锚点图 (%d×%d)', v, size(graph_data, 1), size(graph_data, 2)));
    xlabel('锚点索引');
    ylabel('样本索引');
    colorbar;
end
% 4.3 在命令行显示统计信息
fprintf('\n=== 锚点图统计摘要 ===\n');
for v = 1:length(anchor_graphs)
    graph = anchor_graphs{v};
    nnz_count = nnz(graph);
    total_elements = numel(graph);
    sparsity = nnz_count / total_elements;
    
    fprintf('视图%d: ', v);
    fprintf('大小 %d×%d, ', size(graph, 1), size(graph, 2));
    fprintf('非零元素 %d (稀疏度 %.2f%%), ', nnz_count, sparsity*100);
end

fprintf('\n=== Demo完成 ===\n');