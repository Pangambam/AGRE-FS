function [optimal_features, accuracy_trace, time_taken] = fixed_rate_rfe(X, y, classifier_type, keep_fraction, plot_flag)
% FIXED_RATE_RFE: RFE with a configurable fixed elimination rate.
%   Used in the ablation study to compare different fixed fractions
%   against the adaptive AGRE method.
%
% Inputs:
%   X               : n x d data matrix
%   y               : n x 1 label vector
%   classifier_type : 'linear_svm', 'rbf_svm', or 'random_forest'
%   keep_fraction   : Fraction of features to keep per iteration (e.g., 0.5, 0.618, 0.7)
%   plot_flag       : (Optional) true to plot. Default = false.
%
% Outputs:
%   optimal_features : Indices of the best feature subset
%   accuracy_trace   : Accuracy at each feature count
%   time_taken       : Total runtime in seconds

if nargin < 5
    plot_flag = false;
end

tic;

% --- 1. Initialize ---
current_features = 1:size(X, 2);
num_features = length(current_features);
accuracy_trace = zeros(1, num_features);
best_accuracy = 0;
best_subset = current_features;

num_classes = length(unique(y));

% --- 2. Recursive Elimination Loop ---
while num_features >= 2
    
    % --- 2.1: Evaluate current subset ---
    X_subset = X(:, current_features);
    current_accuracy = evaluate_classifier(X_subset, y, classifier_type);
    accuracy_trace(num_features) = current_accuracy;
    
    if current_accuracy > best_accuracy
        best_accuracy = current_accuracy;
        best_subset = current_features;
    end
    
    % --- 2.2: Rank features by importance ---
    switch classifier_type
        case 'linear_svm'
            if num_classes > 2
                mdl = fitcecoc(X_subset, y, 'Learners', templateSVM('KernelFunction', 'linear', 'Standardize', true));
                feature_weights = zeros(size(X_subset, 2), 1);
                for l = 1:numel(mdl.BinaryLearners)
                    feature_weights = feature_weights + abs(mdl.BinaryLearners{l}.Beta);
                end
            else
                mdl = fitcsvm(X_subset, y, 'KernelFunction', 'linear', 'Standardize', true);
                feature_weights = abs(mdl.Beta);
                if size(feature_weights, 1) < size(feature_weights, 2)
                    feature_weights = feature_weights';
                end
            end
            
        case 'rbf_svm'
            if num_classes > 2
                mdl = fitcecoc(X_subset, y, 'Learners', templateSVM('KernelFunction', 'rbf', 'Standardize', true, 'KernelScale', 'auto'));
            else
                mdl = fitcsvm(X_subset, y, 'KernelFunction', 'rbf', 'Standardize', true, 'KernelScale', 'auto');
            end
            original_acc = evaluate_classifier(X_subset, y, classifier_type);
            feature_weights = zeros(size(X_subset, 2), 1);
            for f = 1:size(X_subset, 2)
                X_perm = X_subset;
                X_perm(:, f) = X_perm(randperm(size(X_perm, 1)), f);
                perm_acc = evaluate_classifier(X_perm, y, classifier_type);
                feature_weights(f) = max(0, original_acc - perm_acc);
            end
            
        case 'random_forest'
            mdl = fitcensemble(X_subset, y, 'Method', 'Bag', 'NumLearningCycles', 50);
            feature_weights = predictorImportance(mdl);
            if size(feature_weights, 1) < size(feature_weights, 2)
                feature_weights = feature_weights';
            end
            
        otherwise
            error('Classifier type not supported.');
    end
    
    % Sort features by importance (ascending)
    [~, sort_idx] = sort(feature_weights, 'ascend');
    sorted_features = current_features(sort_idx);
    
    % --- 2.3: Apply fixed-rate cut (floor to guarantee ≥1 feature removed) ---
    num_to_keep = floor(num_features * keep_fraction);
    num_to_keep = min(num_features - 1, max(1, num_to_keep));
    
    features_to_keep = sorted_features(end - num_to_keep + 1 : end);
    
    % --- 2.4: Update ---
    current_features = features_to_keep;
    num_features = length(current_features);
end

% --- 3. Handle last feature ---
X_subset = X(:, current_features);
current_accuracy = evaluate_classifier(X_subset, y, classifier_type);
accuracy_trace(num_features) = current_accuracy;
if current_accuracy > best_accuracy
    best_subset = current_features;
end

% --- 4. Output ---
optimal_features = best_subset;
time_taken = toc;

% --- 5. Plot ---
if plot_flag
    figure;
    plot(1:length(accuracy_trace), accuracy_trace, 'b-o', 'LineWidth', 2, ...
         'MarkerSize', 6, 'MarkerFaceColor', 'b');
    xlabel('Number of Features Retained', 'FontSize', 12);
    ylabel('5-Fold CV Accuracy', 'FontSize', 12);
    title(sprintf('Fixed-Rate RFE (keep=%.1f%%): Accuracy vs. Features', keep_fraction*100), 'FontSize', 14);
    grid on;
    
    [~, opt_idx] = max(accuracy_trace);
    hold on;
    plot(opt_idx, max(accuracy_trace), 'r*', 'MarkerSize', 15, 'LineWidth', 2);
    legend('Accuracy Trace', 'Optimal Subset', 'Location', 'best');
    hold off;
end

end
