function [selected_features, acc] = dt_fs(X, y)
% DT_FS: Decision Tree based feature selection

% Train a decision tree
mdl = fitctree(X, y, 'CrossVal', 'off', 'MaxNumSplits', 20);

% Get predictor importance
imp = predictorImportance(mdl);
if size(imp, 1) < size(imp, 2)
    imp = imp';
end

% Sort by importance
[~, idx] = sort(imp, 'descend');

% Keep features with positive importance, or top 50% if none
positive_feats = find(imp > 0);
if ~isempty(positive_feats)
    selected_features = idx(positive_feats);
else
    % Keep top 50%
    k = max(1, ceil(length(idx) / 2));
    selected_features = idx(1:k);
end

% Ensure at least 1 feature
if isempty(selected_features)
    selected_features = 1:min(5, size(X, 2));
end

acc = evaluate_classifier(X(:, selected_features), y, 'linear_svm');

end