function [optimal_features, accuracy_trace, time_taken, rate_log] = agre_fs(X, y, classifier_type, plot_flag)
% AGRE_FS: Adaptive Golden Ratio Elimination for Feature Selection
%   Dynamically adjusts the elimination rate using a hierarchy of Golden
%   Ratio powers (phi^-1, phi^-2, phi^-3) based on the accuracy gradient.
%
%   Unlike fixed-step RFE, AGRE responds to the data:
%     - If accuracy is improving  -> aggressive elimination (keep 61.8%)
%     - If accuracy is at plateau -> moderate elimination  (keep 38.2%)
%     - If accuracy is dropping   -> conservative elimination (keep 76.4%)
%
% Inputs:
%   X               : n x d data matrix (samples x features)
%   y               : n x 1 label vector
%   classifier_type : 'linear_svm', 'rbf_svm', or 'random_forest'
%   plot_flag       : (Optional) true to plot accuracy trace. Default = true.
%
% Outputs:
%   optimal_features : Indices of the best feature subset found
%   accuracy_trace   : Accuracy at each feature count during elimination
%   time_taken       : Total runtime in seconds
%   rate_log         : Struct array logging the adaptive rate at each step
%                      Fields: iteration, num_features, accuracy, delta_acc,
%                              regime, keep_rate, num_kept

% Set default for plot_flag
if nargin < 4
    plot_flag = true;
end

tic;

% --- 1. Initialize ---
phi = (1 + sqrt(5)) / 2;  % Golden Ratio = 1.6180339887...

% Golden Ratio power hierarchy
% IMPORTANT: "Aggressive" means more features REMOVED, not retained.
%   - Aggressive: accuracy improving → remove more → keep 38.2%  (phi^-2)
%   - Moderate:   plateau            → standard   → keep 61.8%  (phi^-1)
%   - Conservative: accuracy dropping → remove less → keep 76.4% (1-phi^-3)
RATE_AGGRESSIVE   = 1 / phi^2;     % 0.3820 — keep 38.2% (remove 61.8%)
RATE_MODERATE     = 1 / phi;       % 0.6180 — keep 61.8% (remove 38.2%)
RATE_CONSERVATIVE = 1 - 1/phi^3;   % 0.7639 — keep 76.4% (remove 23.6%)

% Accuracy gradient thresholds
DELTA_POSITIVE = 0.001;   % Accuracy improvement threshold
DELTA_NEGATIVE = -0.001;  % Accuracy decline threshold

current_features = 1:size(X, 2);
num_features = length(current_features);
accuracy_trace = zeros(1, num_features);
best_accuracy = 0;
best_subset = current_features;

% Detect number of classes
num_classes = length(unique(y));

% Rate logging
rate_log = struct('iteration', {}, 'num_features', {}, 'accuracy', {}, ...
                  'delta_acc', {}, 'regime', {}, 'keep_rate', {}, 'num_kept', {});

prev_accuracy = NaN;  % No previous accuracy at start
iteration = 0;

% --- 2. Adaptive Recursive Elimination Loop ---
while num_features >= 2
    iteration = iteration + 1;
    
    % --- 2.1: Evaluate current subset ---
    X_subset = X(:, current_features);
    current_accuracy = evaluate_classifier(X_subset, y, classifier_type);
    accuracy_trace(num_features) = current_accuracy;
    
    if current_accuracy > best_accuracy
        best_accuracy = current_accuracy;
        best_subset = current_features;
    end
    
    % --- 2.2: ADAPTIVE RATE SELECTION (Core Novelty) ---
    if isnan(prev_accuracy)
        % First iteration: use aggressive rate (default)
        keep_rate = RATE_AGGRESSIVE;
        regime = 'initial';
    else
        delta_acc = current_accuracy - prev_accuracy;
        
        if delta_acc > DELTA_POSITIVE
            % Accuracy is IMPROVING → eliminate aggressively (remove more)
            keep_rate = RATE_AGGRESSIVE;    % Keep 38.2% (remove 61.8%)
            regime = 'aggressive';
        elseif delta_acc < DELTA_NEGATIVE
            % Accuracy is DROPPING → slow down, be conservative (remove less)
            keep_rate = RATE_CONSERVATIVE;  % Keep 76.4% (remove 23.6%)
            regime = 'conservative';
        else
            % Accuracy at PLATEAU → use moderate rate
            keep_rate = RATE_MODERATE;      % Keep 61.8% (remove 38.2%)
            regime = 'moderate';
        end
    end
    
    prev_accuracy = current_accuracy;
    
    % --- 2.3: Rank features by importance ---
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
            % RBF SVM: Use permutation importance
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
    
    % --- 2.4: Apply the ADAPTIVE Golden Cut ---
    % Use FLOOR (not ceil) to guarantee at least 1 feature is eliminated.
    % ceil() can equal num_features for small sets + conservative rate,
    % causing an infinite loop (e.g., ceil(4 * 0.7639) = ceil(3.056) = 4).
    % floor(4 * 0.7639) = floor(3.056) = 3 → 1 feature removed. Correct.
    num_to_keep = floor(num_features * keep_rate);
    
    % Safety bounds: must keep at least 1, must remove at least 1
    num_to_keep = min(num_features - 1, max(1, num_to_keep));
    
    % --- 2.5: Log the adaptive rate decision ---
    log_entry.iteration = iteration;
    log_entry.num_features = num_features;
    log_entry.accuracy = current_accuracy;
    if iteration == 1
        log_entry.delta_acc = NaN;
    else
        log_entry.delta_acc = current_accuracy - accuracy_trace(rate_log(end).num_features);
    end
    log_entry.regime = regime;
    log_entry.keep_rate = keep_rate;
    log_entry.num_kept = num_to_keep;
    rate_log(end+1) = log_entry;
    
    % --- 2.6: Keep top features ---
    features_to_keep = sorted_features(end - num_to_keep + 1 : end);
    
    % --- 2.7: Update ---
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

% --- 5. Print rate transition summary ---
fprintf('    AGRE Rate Transitions:\n');
for k = 1:length(rate_log)
    fprintf('      Iter %d: %d feat -> %d feat [%s, keep=%.1f%%, acc=%.4f]\n', ...
        rate_log(k).iteration, rate_log(k).num_features, rate_log(k).num_kept, ...
        rate_log(k).regime, rate_log(k).keep_rate * 100, rate_log(k).accuracy);
end

% --- 6. Plot (only if plot_flag is true) ---
if plot_flag
    figure('Position', [100, 100, 900, 400]);
    
    % --- Subplot 1: Accuracy trace with regime color coding ---
    subplot(1, 2, 1);
    plot(1:length(accuracy_trace), accuracy_trace, 'b-o', 'LineWidth', 2, ...
         'MarkerSize', 6, 'MarkerFaceColor', 'b');
    xlabel('Number of Features Retained', 'FontSize', 12);
    ylabel('5-Fold CV Accuracy', 'FontSize', 12);
    title('AGRE-FS: Accuracy vs. Feature Subset Size', 'FontSize', 14);
    grid on;
    ax = gca; ax.FontSize = 11;
    
    [~, opt_idx] = max(accuracy_trace);
    hold on;
    plot(opt_idx, max(accuracy_trace), 'r*', 'MarkerSize', 15, 'LineWidth', 2);
    
    % Color-code elimination points by regime
    colors = struct('initial', [0.5 0.5 0.5], 'aggressive', [0 0.6 0], ...
                    'moderate', [0 0.4 0.8], 'conservative', [0.9 0.1 0.1]);
    for k = 1:length(rate_log)
        nf = rate_log(k).num_features;
        if nf <= length(accuracy_trace) && accuracy_trace(nf) > 0
            c = colors.(rate_log(k).regime);
            plot(nf, accuracy_trace(nf), 's', 'MarkerSize', 10, ...
                 'MarkerFaceColor', c, 'MarkerEdgeColor', c);
        end
    end
    legend('Accuracy Trace', 'Optimal Subset', 'Location', 'best');
    hold off;
    
    % --- Subplot 2: Elimination rate per iteration ---
    subplot(1, 2, 2);
    iters = [rate_log.iteration];
    rates = [rate_log.keep_rate] * 100;
    bar(iters, rates, 'FaceColor', [0.2 0.5 0.8]);
    xlabel('Iteration', 'FontSize', 12);
    ylabel('Features Kept (%)', 'FontSize', 12);
    title('Adaptive Elimination Rate per Iteration', 'FontSize', 14);
    grid on;
    ax = gca; ax.FontSize = 11;
    ylim([0 100]);
    
    % Add horizontal reference lines for the three regimes
    hold on;
    yline(61.8, '--g', 'Aggressive (61.8%)', 'LineWidth', 1.5, 'FontSize', 9);
    yline(38.2, '--b', 'Moderate (38.2%)', 'LineWidth', 1.5, 'FontSize', 9);
    yline(76.4, '--r', 'Conservative (76.4%)', 'LineWidth', 1.5, 'FontSize', 9);
    hold off;
end

end
