function [AOpt] = OptimalManifold(A, m)
    if ~iscell(A)
        error('Input A must be a cell array');
    end
    [rows, cols] = size(A{1});
    
    AOpt = zeros(rows, cols, m);
    
    for i = 1:m
        if ~isequal(size(A{i}), [rows, cols])
            error('All matrices in cell array must have the same size');
        end
        AOpt(:,:,i) = A{i};
    end
    AOpt = max(AOpt, [], 3);
end