function [acc, precision, recall, f1] = evaluate_classifier(X, y, classifier_type)
% EVALUATE_CLASSIFIER: Evaluate classifier with 5-fold CV (Sequential CV)
% 
% Inputs:
%   X                : n x d matrix (samples x features)
%   y                : n x 1 vector (labels, can be 1,2,3... for multi-class)
%   classifier_type  : 'linear_svm', 'rbf_svm', 'random_forest', or 'knn'
%
% Outputs:
%   acc              : 5-fold cross-validation accuracy (0 to 1)
%   precision        : Macro-averaged precision (0 to 1)
%   recall           : Macro-averaged recall (0 to 1)
%   f1               : Macro-averaged F1-score (0 to 1)
%
% NOTE: Cross-validation runs sequentially. Parallelization is handled at
%       the outer level (parfor over datasets) in master_experiment.m.

% --- Ensure correct dimensions ---
if size(X, 1) == 1
    X = X';
end
if size(y, 1) < size(y, 2)
    y = y';
end

% Detect number of unique classes
num_classes = length(unique(y));

% --- Handle special case: only 1 feature ---
if size(X, 2) == 1
    if num_classes > 2
        mdl = fitcecoc(X, y, 'Learners', templateSVM('KernelFunction', 'linear', 'Standardize', true));
    else
        mdl = fitcsvm(X, y, 'KernelFunction', 'linear', 'Standardize', true);
    end
    
    % 5-fold cross-validation
    cv_mdl = crossval(mdl, 'KFold', 5);
    
    acc = 1 - kfoldLoss(cv_mdl);
    y_pred = kfoldPredict(cv_mdl);
    [precision, recall, f1] = compute_metrics(y, y_pred);
    return;
end

% --- Train model based on classifier type ---
switch classifier_type
    
    case 'linear_svm'
        if num_classes > 2
            mdl = fitcecoc(X, y, 'Learners', templateSVM('KernelFunction', 'linear', 'Standardize', true));
        else
            mdl = fitcsvm(X, y, 'KernelFunction', 'linear', 'Standardize', true, 'BoxConstraint', 1);
        end
        
    case 'rbf_svm'
        if num_classes > 2
            mdl = fitcecoc(X, y, 'Learners', templateSVM('KernelFunction', 'rbf', 'Standardize', true, 'KernelScale', 'auto'));
        else
            mdl = fitcsvm(X, y, 'KernelFunction', 'rbf', 'Standardize', true, 'BoxConstraint', 1, 'KernelScale', 'auto');
        end
        
    case 'random_forest'
        mdl = fitcensemble(X, y, 'Method', 'Bag', 'NumLearningCycles', 50);
        
    case 'knn'
        mdl = fitcknn(X, y, 'NumNeighbors', 5, 'Standardize', true);
        
    otherwise
        error('Classifier type not supported. Use ''linear_svm'', ''rbf_svm'', ''random_forest'', or ''knn''.');
end

% --- Sequential 5-fold Cross-Validation ---
try
    cv_mdl = crossval(mdl, 'KFold', 5);
    y_pred = kfoldPredict(cv_mdl);
    acc = 1 - kfoldLoss(cv_mdl);
catch
    % Fallback to 3-fold if 5-fold fails (very small datasets)
    cv_mdl = crossval(mdl, 'KFold', 3);
    y_pred = kfoldPredict(cv_mdl);
    acc = 1 - kfoldLoss(cv_mdl);
end

% --- Compute all metrics ---
[precision, recall, f1] = compute_metrics(y, y_pred);

end

% =========================================================================
% HELPER FUNCTION: Compute Precision, Recall, F1 (Macro-Averaged)
% =========================================================================
function [precision, recall, f1] = compute_metrics(y_true, y_pred)
    % Compute confusion matrix
    C = confusionmat(y_true, y_pred);
    num_classes = size(C, 1);
    
    % Initialize
    precision = 0;
    recall = 0;
    f1 = 0;
    
    % If only 1 class (edge case), return perfect scores
    if num_classes == 1
        precision = 1;
        recall = 1;
        f1 = 1;
        return;
    end
    
    % Compute per-class metrics
    for i = 1:num_classes
        % True Positives: correctly classified as class i
        TP = C(i, i);
        
        % False Positives: predicted as class i but actually not
        FP = sum(C(:, i)) - TP;
        
        % False Negatives: actually class i but predicted as something else
        FN = sum(C(i, :)) - TP;
        
        % Precision: TP / (TP + FP)
        if (TP + FP) > 0
            prec_i = TP / (TP + FP);
        else
            prec_i = 0;
        end
        
        % Recall: TP / (TP + FN)
        if (TP + FN) > 0
            rec_i = TP / (TP + FN);
        else
            rec_i = 0;
        end
        
        % F1: harmonic mean of precision and recall
        if (prec_i + rec_i) > 0
            f1_i = 2 * (prec_i * rec_i) / (prec_i + rec_i);
        else
            f1_i = 0;
        end
        
        % Accumulate for macro-averaging
        precision = precision + prec_i;
        recall = recall + rec_i;
        f1 = f1 + f1_i;
    end
    
    % Macro-average (average over all classes)
    precision = precision / num_classes;
    recall = recall / num_classes;
    f1 = f1 / num_classes;
    
    % Clamp to [0, 1] to avoid numerical errors
    precision = max(0, min(1, precision));
    recall = max(0, min(1, recall));
    f1 = max(0, min(1, f1));
end