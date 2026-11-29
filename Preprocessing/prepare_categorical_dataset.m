function prepare_categorical_dataset(inputFile, outputFile, delimiter, labelCol)
% PREPARE_CATEGORICAL_DATASET: Convert categorical dataset to numerical format
% 
% Inputs:
%   inputFile   : Path to input file (CSV, TXT, or .data)
%   outputFile  : Path to output .mat file (e.g., 'Data/mushroom.mat')
%   delimiter   : Delimiter used in file (default: ',')
%   labelCol    : Index of the label column (default: last column)
%
% Output:
%   Saves a .mat file with variables 'X' (numeric matrix) and 'y' (numeric vector)
%
% Example:
%   prepare_categorical_dataset('mushroom.csv', 'Data/mushroom.mat', ',', 1);

% --- Set defaults ---
if nargin < 3 || isempty(delimiter)
    delimiter = ',';
end
if nargin < 4 || isempty(labelCol)
    labelCol = NaN;  % Will be set to last column later
end

fprintf('Reading file: %s\n', inputFile);

% --- 1. Load the data as a table ---
try
    % Read as text with specified delimiter
    % 'TextType', 'string' ensures we get string arrays instead of cell arrays
    T = readtable(inputFile, 'Delimiter', delimiter, 'ReadVariableNames', false, ...
                  'FileType', 'text', 'TextType', 'string');
catch
    % Fallback: try reading with whitespace delimiter (for .data files)
    T = readtable(inputFile, 'Delimiter', ' ', 'ReadVariableNames', false, ...
                  'FileType', 'text', 'MultipleDelimsAsOne', true, 'TextType', 'string');
end

fprintf('Loaded %d rows, %d columns\n', height(T), width(T));

% --- 2. If labelCol is not specified, use the last column ---
if isnan(labelCol)
    labelCol = width(T);
end

% --- 3. Convert all columns to string arrays first (to avoid cell issues) ---
for c = 1:width(T)
    if iscell(T{:, c})
        T{:, c} = string(T{:, c});
    end
end

% --- 4. Separate features and labels ---
y_raw = T{:, labelCol};          % Labels (string or categorical)
X_table = T(:, setdiff(1:width(T), labelCol));  % Features

% --- 5. Convert labels to numeric (1, 2, 3, ...) ---
% If labels are strings, get unique values and map to indices
if isstring(y_raw) || iscell(y_raw)
    unique_labels = unique(y_raw);
    y = zeros(length(y_raw), 1);
    for i = 1:length(y_raw)
        y(i) = find(unique_labels == y_raw(i));
    end
else
    % If already categorical or numeric
    y = double(y_raw);
end

% Ensure labels start from 1
if min(y) == 0
    y = y + 1;
end

fprintf('Labels converted to %d classes\n', length(unique(y)));

% --- 6. Convert categorical features to dummy variables (One-Hot Encoding) ---
fprintf('Converting categorical features to dummy variables...\n');
X_dummy = [];

for c = 1:width(X_table)
    col = X_table{:, c};
    
    % Convert to categorical if not already
    if ~iscategorical(col)
        col = categorical(col);
    end
    
    % Create dummy variables (one column per category)
    d = dummyvar(col);
    X_dummy = [X_dummy, d];
end

fprintf('Dummy variables created: %d features\n', size(X_dummy, 2));

% --- 7. Remove constant columns (all zeros or all ones) ---
constant_cols = (var(X_dummy) == 0);  % Variance = 0 means constant
if any(constant_cols)
    X_dummy = X_dummy(:, ~constant_cols);
    fprintf('Removed %d constant columns\n', sum(constant_cols));
    fprintf('Final features: %d\n', size(X_dummy, 2));
end

% --- 8. Assign final variables ---
X = X_dummy;

% --- 9. Save to .mat file ---
save(outputFile, 'X', 'y');

fprintf('Dataset saved to: %s\n', outputFile);
fprintf('Samples: %d\n', size(X, 1));
fprintf('Features: %d\n', size(X, 2));
fprintf('Classes: %d\n', length(unique(y)));
fprintf('Label values: %s\n', mat2str(unique(y(:)')));

end