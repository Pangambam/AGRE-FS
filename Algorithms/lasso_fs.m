function [selected_features, acc] = lasso_fs(X, y)
% LASSO_FS: Feature selection using L1 regularization (Lasso)

% Use Lasso with 5-fold CV
try
    [B, FitInfo] = lasso(X, y, 'CV', 5, 'Standardize', true);
    
    % Select features with non-zero coefficients at minimum MSE
    min_idx = FitInfo.IndexMinMSE;
    selected_features = find(B(:, min_idx) ~= 0);
    
    % If no features selected, pick top 10 by coefficient magnitude
    if isempty(selected_features)
        [~, idx] = sort(abs(B(:, 1)), 'descend');
        selected_features = idx(1:min(10, size(X, 2)));
    end
    
catch
    % Fallback: use simple correlation-based selection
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