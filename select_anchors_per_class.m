function X1 = select_anchors_per_class(Y, samples_per_class)
% 从每个类别中随机选择指定数量的样本作为锚点
% 输入:
%   Y: 标签向量 (N x 1)
%   samples_per_class: 每个类别选择的样本数（默认为1）
% 输出:
%   X1: 选中的锚点索引向量

if nargin < 2
    samples_per_class = 1;
end

% 获取所有唯一的类别标签
unique_labels = unique(Y);
num_classes = length(unique_labels);

fprintf('从每个类别选择 %d 个样本作为锚点\n', samples_per_class);
fprintf('类别数量: %d\n', num_classes);

% 初始化锚点索引数组
X1 = [];

for i = 1:num_classes
    % 找到属于当前类别的所有样本索引
    class_indices = find(Y == unique_labels(i));
    num_samples_in_class = length(class_indices);
    
    % 确定实际选择的样本数（不超过该类别的样本总数）
    actual_samples = min(samples_per_class, num_samples_in_class);
    
    if actual_samples < samples_per_class
        fprintf('  警告: 类别 %d 只有 %d 个样本，少于请求的 %d 个\n', ...
            unique_labels(i), num_samples_in_class, samples_per_class);
    end
    
    % 随机选择样本（不重复）
    selected_idx = randperm(num_samples_in_class, actual_samples);
    selected_anchors = class_indices(selected_idx);
    
    X1 = [X1; selected_anchors];
    
    fprintf('  类别 %d: 选择了 %d 个样本 (该类共有 %d 个样本)\n', ...
        unique_labels(i), actual_samples, num_samples_in_class);
end

fprintf('总共选择了 %d 个锚点\n', length(X1));
fprintf('锚点索引示例: %s', mat2str(X1(1:min(20, length(X1)))'));
if length(X1) > 20
    fprintf(' ...');
end
fprintf('\n');

end