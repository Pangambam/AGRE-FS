function [optimal_features, accuracy_trace, time_taken] = phi_rfe(X, y, classifier_type, plot_flag)
% PHI_RFE: Golden Ratio Recursive Feature Elimination (Multi-Class Compatible)
%   plot_flag : (Optional) true to plot accuracy trace, false to skip. Default = true.

% Set default for plot_flag
if nargin < 4
    plot_flag = true;
end

tic;

% --- 1. Initialize ---
phi = (1 + sqrt(5)) / 2;
current_features = 1:size(X, 2);
num_features = length(current_features);
accuracy_trace = zeros(1, num_features);
best_accuracy = 0;
best_subset = current_features;

% Detect number of classes (for multi-class ranking logic)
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
                % === MULTI-CLASS LINEAR SVM ===
                mdl = fitcecoc(X_subset, y, 'Learners', templateSVM('KernelFunction', 'linear', 'Standardize', true));
                
                feature_weights = zeros(size(X_subset, 2), 1);
                for l = 1:numel(mdl.BinaryLearners)
                    feature_weights = feature_weights + abs(mdl.BinaryLearners{l}.Beta);
                end
                
            else
                % === BINARY LINEAR SVM ===
                mdl = fitcsvm(X_subset, y, 'KernelFunction', 'linear', 'Standardize', true);
                feature_weights = abs(mdl.Beta);
                if size(feature_weights, 1) < size(feature_weights, 2)
                    feature_weights = feature_weights';
                end
            end
            
        case 'rbf_svm'
            % RBF SVM: Use permutation importance (works for any class count)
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
    
    % Sort features by importance (ascending = least important first)
    [~, sort_idx] = sort(feature_weights, 'ascend');
    sorted_features = current_features(sort_idx);
    
    % --- 2.3: THE GOLDEN CUT (FIXED for small numbers) ---
    num_to_keep = ceil(num_features / phi);
    
    if num_to_keep >= num_features
        num_to_keep = num_features - 1;
    end
    
    if num_to_keep < 1
        num_to_keep = 1;
    end
    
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

% --- 5. Plot (only if plot_flag is true) ---
if plot_flag
    figure;
    plot(1:length(accuracy_trace), accuracy_trace, 'b-o', 'LineWidth', 2, ...
         'MarkerSize', 6, 'MarkerFaceColor', 'b');
    xlabel('Number of Features Retained', 'FontSize', 12);
    ylabel('5-Fold CV Accuracy', 'FontSize', 12);
    title(['Phi-RFE: Accuracy vs. Feature Subset Size (', classifier_type, ')'], 'FontSize', 14);
    grid on;
    ax = gca;
    ax.FontSize = 11;
    
    [~, opt_idx] = max(accuracy_trace);
    hold on;
    plot(opt_idx, max(accuracy_trace), 'r*', 'MarkerSize', 15, 'LineWidth', 2);
    legend('Accuracy Trace', 'Optimal Subset', 'Location', 'best');
    hold off;
end

end