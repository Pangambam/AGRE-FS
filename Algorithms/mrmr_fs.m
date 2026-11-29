function [selected_features, acc] = mrmr_fs(X, y)
% MRMR_FS: Minimum Redundancy Maximum Relevance feature selection
% Uses built-in mRMR if available, otherwise falls back to correlation ranking.

num_feat = size(X, 2);

% --- Try MATLAB's built-in mRMR (requires Statistics & ML Toolbox) ---
try
    idx = fsrmrmr(X, y, 'NumNeighbors', 5);
    
    % Keep top 50% of features
    k = max(1, ceil(num_feat / 2));
    selected_features = idx(1:k);
    
catch
    % --- FALLBACK: Use correlation with the target (works 100% of the time) ---
    % This is faster and more stable than ANOVA.
    corr_vals = zeros(num_feat, 1);
    for f = 1:num_feat
        % Correlation between feature and target (absolute value)
        r = corrcoef(X(:, f), y);
        corr_vals(f) = abs(r(1, 2));
    end
    
    % If any correlation is NaN (constant feature), replace with 0
    corr_vals(isnan(corr_vals)) = 0;
    
    % Sort by correlation (descending)
    [~, idx] = sort(corr_vals, 'descend');
    
    % Keep top 50% (or at least 1 feature)
    k = max(1, ceil(num_feat / 2));
    selected_features = idx(1:k);
end

% Ensure we have at least 1 feature
if isempty(selected_features)
    selected_features = 1:min(5, num_feat);
end

% Evaluate the selected features
acc = evaluate_classifier(X(:, selected_features), y, 'linear_svm');

end