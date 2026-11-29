function [best_features, acc_trace] = standard_rfe(X, y, classifier_type)
% STANDARD_RFE: Standard Recursive Feature Elimination (Multi-Class Compatible)
% Deletes the least important feature one at a time

% Detect number of classes
num_classes = length(unique(y));

current_features = 1:size(X, 2);
num_features = length(current_features);
best_accuracy = 0;
best_features = current_features;
acc_trace = zeros(1, num_features);

while num_features >= 2
    fprintf('  RFE Iteration: %d features remaining...\n', num_features);
    % Evaluate current subset
    X_subset = X(:, current_features);
    current_accuracy = evaluate_classifier(X_subset, y, classifier_type);
    acc_trace(num_features) = current_accuracy;
    
    if current_accuracy > best_accuracy
        best_accuracy = current_accuracy;
        best_features = current_features;
    end
    
    % --- Rank features (Multi-Class Aware) ---
    if num_classes > 2
        % MULTI-CLASS: Use fitcecoc and sum weights from binary learners
        mdl = fitcecoc(X_subset, y, 'Learners', templateSVM('KernelFunction', 'linear', 'Standardize', true));
        
        feature_weights = zeros(size(X_subset, 2), 1);
        for l = 1:numel(mdl.BinaryLearners)
            feature_weights = feature_weights + abs(mdl.BinaryLearners{l}.Beta);
        end
    else
        % BINARY: Use standard fitcsvm
        mdl = fitcsvm(X_subset, y, 'KernelFunction', 'linear', 'Standardize', true);
        feature_weights = abs(mdl.Beta);
        if size(feature_weights, 1) < size(feature_weights, 2)
            feature_weights = feature_weights';
        end
    end
    
    % Find the LEAST important feature and delete it
    [~, min_idx] = min(feature_weights);
    current_features(min_idx) = [];
    num_features = length(current_features);
end

% Handle last feature
X_subset = X(:, current_features);
current_accuracy = evaluate_classifier(X_subset, y, classifier_type);
acc_trace(num_features) = current_accuracy;
if current_accuracy > best_accuracy
    best_features = current_features;
end

end