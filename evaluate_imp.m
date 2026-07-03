% Evaluation script for improved segmentation model
clear; close all; clc;

%% 1. LOAD DATA
imageDir = fullfile('cw_data','images');
labelDir = fullfile('cw_data','segmentation');

imds = imageDatastore(imageDir);
classNames = ["background","crop","weed"];
labelIDs = [
    0   0   0;
    0   255 0;
    255 0   0
];
pxds = pixelLabelDatastore(labelDir, classNames, labelIDs);

%% 2. RESIZE
inputSize2D = [483 648];
imds.ReadFcn = @(x) imresize(imread(x), inputSize2D);
pxds.ReadFcn = @(x) imresize(imread(x), inputSize2D, 'nearest');

%% 3. SAME TRAINING & VALIDATION SPLIT AS TRAINING
rng(42);
numImages   = numel(imds.Files);
shuffledIdx = randperm(numImages);
numTrain = 40;
valIdx   = shuffledIdx(numTrain+1:end);
imdsVal = subset(imds, valIdx);
pxdsVal = subset(pxds, valIdx);

%% 4. LOAD TRAINED MODEL
load('segmentnet_imp.mat', 'net');
disp('Model loaded successfully.');

%% 5. QUALITATIVE: VISUALISE PREDICTIONS ON VALIDATION SET
disp('Visualising predictions on validation images...');
numToShow = min(3, numel(imdsVal.Files));

for i = 1:numToShow
    I      = readimage(imdsVal, i);
    GT     = readimage(pxdsVal, i);
    pred   = semanticseg(I, net);

    % Resize prediction back to original resolution
    I_orig    = imread(imdsVal.Files{i});
    predFinal = imresize(pred, [size(I_orig,1) size(I_orig,2)], 'nearest');

    figure;
    subplot(1,3,1)
    imshow(I_orig)
    title(['Original Image ' num2str(i)])

    subplot(1,3,2)
    imshow(labeloverlay(I, GT))
    title('Ground Truth')

    subplot(1,3,3)
    imshow(labeloverlay(I_orig, predFinal))
    title('Prediction (original resolution)')
end

%% 6. QUANTITATIVE: RUN SEGMENTATION ON FULL VALIDATION SET
disp('Running segmentation on validation set...');
pxdsResults = semanticseg(imdsVal, net, ...
    'MiniBatchSize', 4, ...
    'WriteLocation', tempdir, ...
    'Verbose',       false);

%% 7. EVALUATE METRICS
disp('Evaluating segmentation metrics...');
metrics = evaluateSemanticSegmentation(pxdsResults, pxdsVal, 'Verbose', false);

%% 8. DISPLAY RESULTS
disp('========== DATASET METRICS ==========');
disp(metrics.DataSetMetrics);

disp('========== CLASS METRICS ==========');
disp(metrics.ClassMetrics);

fprintf('Mean IoU:       %.4f\n', metrics.DataSetMetrics.MeanIoU);
fprintf('Mean Accuracy:  %.4f\n', metrics.DataSetMetrics.MeanAccuracy);
fprintf('Global Accuracy:%.4f\n', metrics.DataSetMetrics.GlobalAccuracy);

disp('--- Per-class IoU ---');
for i = 1:numel(classNames)
    fprintf('  %s: %.4f\n', classNames(i), metrics.ClassMetrics.IoU(i));
end

%% 9. CONFUSION MATRIX
confValues = metrics.ConfusionMatrix.Variables;
figure;
confusionchart(confValues, classNames, 'Normalization', 'row-normalized');
title('Confusion Matrix — Improved Model (Transfer Learning)');

%% 10. IoU HISTOGRAM
figure;
histogram(metrics.ImageMetrics.MeanIoU, 10);
title('IoU Distribution per Image — Improved Model');
xlabel('Mean IoU');
ylabel('Frequency');

%% 11. WORST AND BEST CASES
[sortedIoU, sortedIdx] = sort(metrics.ImageMetrics.MeanIoU);

% Worst image
worstIdx  = sortedIdx(1);
I_worst   = readimage(imdsVal, worstIdx);
GT_worst  = readimage(pxdsVal, worstIdx);
pred_worst = semanticseg(I_worst, net);
I_worst_orig = imread(imdsVal.Files{worstIdx});
pred_worst_final = imresize(pred_worst, ...
    [size(I_worst_orig,1) size(I_worst_orig,2)], 'nearest');

figure;
subplot(1,3,1), imshow(I_worst_orig), title('Worst — Original')
subplot(1,3,2), imshow(labeloverlay(I_worst, GT_worst)), title('Ground Truth')
subplot(1,3,3), imshow(labeloverlay(I_worst_orig, pred_worst_final)), title('Prediction')
sgtitle(sprintf('Worst Image (IoU = %.3f)', sortedIoU(1)));

% Best image
bestIdx  = sortedIdx(end);
I_best   = readimage(imdsVal, bestIdx);
GT_best  = readimage(pxdsVal, bestIdx);
pred_best = semanticseg(I_best, net);
I_best_orig = imread(imdsVal.Files{bestIdx});
pred_best_final = imresize(pred_best, ...
    [size(I_best_orig,1) size(I_best_orig,2)], 'nearest');

figure;
subplot(1,3,1), imshow(I_best_orig), title('Best — Original')
subplot(1,3,2), imshow(labeloverlay(I_best, GT_best)), title('Ground Truth')
subplot(1,3,3), imshow(labeloverlay(I_best_orig, pred_best_final)), title('Prediction')
sgtitle(sprintf('Best Image (IoU = %.3f)', sortedIoU(end)));