function [selected_features, acc] = relieff_fs(X, y)
% RELIEFF_FS: ReliefF feature selection

try
    num_feat = size(X, 2);
    [ranks, ~] = relieff(X, y, 10);
    
    % Sort by importance
    [~, idx] = sort(ranks, 'descend');
    
    % Keep top 50%
    k = max(1, ceil(num_feat / 2));
    selected_features = idx(1:k);
    
catch
    % Fallback: use correlation
    corr_vals = zeros(size(X, 2), 1);
    for f = 1:size(X, 2)
        [r, ~] = corrcoef(X(:, f), y);
        corr_vals(f) = abs(r(1, 2));
    end
    [~, idx] = sort(corr_vals, 'descend');
    selected_features = idx(1:min(10, size(X, 2)));
end

acc = evaluate_classifier(X(:, selected_features), y, 'linear_svm');

end