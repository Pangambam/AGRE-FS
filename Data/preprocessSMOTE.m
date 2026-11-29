function [Xbalanced,Ybalanced] = preprocessSMOTE(X,Y)

    %% ========================================================
    %  STEP 1: Missing Value Imputation
    %  Linear interpolation
    %  ========================================================

    fprintf('\n========================================\n');
    fprintf('STEP 1: Missing Value Imputation\n');
    fprintf('========================================\n');

    % Linear interpolation
    % EndValues='nearest' handles missing values at beginning/end
    Ximputed = fillmissing(X,'linear','EndValues','nearest');

    % Check remaining missing values
    remainingMissing = sum(ismissing(Ximputed),'all');

    fprintf('Missing values after imputation: %d\n', ...
        remainingMissing);

    if remainingMissing > 0
        error('Missing values still remain after imputation.');
    end


    %% ========================================================
    %  STEP 2: Class Distribution
    %  ========================================================

    fprintf('\n========================================\n');
    fprintf('Original Class Distribution\n');
    fprintf('========================================\n');

    tabulate(Y);


    %% ========================================================
    %  STEP 3: Multiclass SMOTE
    %  ========================================================

    Y = Y(:);

    % Classes actually present in the dataset
    classes = unique(Y);

    % Count samples in each class
    counts = zeros(numel(classes),1);

    for i = 1:numel(classes)
        counts(i) = sum(Y == classes(i));
    end

    % Largest class is the target size
    target = max(counts);

    % Start with imputed original data
    Xbalanced = Ximputed;
    Ybalanced = Y;

    fprintf('\n========================================\n');
    fprintf('STEP 2: SMOTE Balancing\n');
    fprintf('Target samples per class: %d\n',target);
    fprintf('========================================\n');


    %% ========================================================
    %  Generate synthetic samples for minority classes
    %  ========================================================

    for i = 1:numel(classes)

        currentClass = classes(i);

        nCurrent = counts(i);
        nNeeded = target - nCurrent;

        % Already balanced
        if nNeeded <= 0
            fprintf('Class %g: %d samples - no SMOTE needed.\n', ...
                currentClass,nCurrent);
            continue
        end

        fprintf('\nClass %g: %d samples -> generating %d synthetic samples...\n', ...
            currentClass,nCurrent,nNeeded);


        % ----------------------------------------------------
        % Extract observations belonging to this class
        % ----------------------------------------------------

        idx = (Y == currentClass);

        Xclass = Ximputed(idx,:);

        nClass = size(Xclass,1);


        % ----------------------------------------------------
        % SMOTE requires at least 2 observations
        % ----------------------------------------------------

        if nClass < 2

            warning(['Class %g has only %d observation. ' ...
                     'SMOTE cannot be performed.'], ...
                     currentClass,nClass);

            continue
        end


        % ----------------------------------------------------
        % Number of nearest neighbors
        % ----------------------------------------------------

        numNeighbors = min(5,nClass-1);


        % ----------------------------------------------------
        % Create SMOTE synthesizer
        % Only the current class is supplied.
        % ----------------------------------------------------

        synthesizer = smoteTabularSynthesizer( ...
            Xclass, ...
            NumNeighbors=numNeighbors);


        % ----------------------------------------------------
        % Generate synthetic observations
        % ----------------------------------------------------

        Xsynthetic = synthesizeTabularData( ...
            synthesizer,nNeeded);


        % ----------------------------------------------------
        % Assign original class label
        % ----------------------------------------------------

        Ysynthetic = repmat( ...
            currentClass, ...
            size(Xsynthetic,1),1);


        % ----------------------------------------------------
        % Add synthetic observations
        % ----------------------------------------------------

        Xbalanced = [Xbalanced; Xsynthetic];
        Ybalanced = [Ybalanced; Ysynthetic];

    end


    %% ========================================================
    %  STEP 4: Final Class Distribution
    %  ========================================================

    fprintf('\n========================================\n');
    fprintf('FINAL BALANCED DATASET\n');
    fprintf('========================================\n');

    tabulate(Ybalanced);

    fprintf('\nOriginal dataset size : %d x %d\n', ...
        size(X,1),size(X,2));

    fprintf('Balanced dataset size : %d x %d\n', ...
        size(Xbalanced,1),size(Xbalanced,2));

end