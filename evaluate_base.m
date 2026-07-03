% Evaluation script for baseline segmentation model

clear; close all; clc;

%% 1. LOAD DATA (SAME AS TRAINING — MUST MATCH)

imageDir = fullfile('cw_data','images');
labelDir = fullfile('cw_data','segmentation');

imds = imageDatastore(imageDir);

classNames = ["background","crop","weed"];

labelIDs = [
    0 0 0;      % background
    0 255 0;    % crop
    255 0 0     % weed
];

pxds = pixelLabelDatastore(labelDir, classNames, labelIDs);

inputSize = [648 480];

% IMPORTANT: SAME preprocessing as training
imds.ReadFcn = @(x) imresize(imread(x), inputSize);
pxds.ReadFcn = @(x) imresize(imread(x), inputSize, 'nearest');

%% 2. LOAD TRAINED MODEL

load('segmentnet_base.mat','net');

disp("Model loaded successfully.");

%% 3. VISUALISE PREDICTIONS (QUALITATIVE ANALYSIS)

numImagesToShow = 5;

for i = 1:numImagesToShow
    
    I = readimage(imds, i);
    GT = readimage(pxds, i);
    
    pred = semanticseg(I, net);

    figure;
    
    subplot(1,3,1)
    imshow(I)
    title(['Original Image ', num2str(i)])

    subplot(1,3,2)
    imshow(labeloverlay(I, GT))
    title('Ground Truth')

    subplot(1,3,3)
    imshow(labeloverlay(I, pred))
    title('Prediction')
    
end

%% 4. RUN FULL DATASET PREDICTION

disp("Running semantic segmentation on full dataset...");

pxdsResults = semanticseg(imds, net);

%% 5. EVALUATION METRICS (QUANTITATIVE)

disp("Evaluating segmentation performance...");

metrics = evaluateSemanticSegmentation(pxdsResults, pxds);

%% 6. DISPLAY RESULTS

disp("========== DATASET METRICS ==========");
disp(metrics.DataSetMetrics);

disp("========== CLASS METRICS ==========");
disp(metrics.ClassMetrics);

meanIoU = metrics.DataSetMetrics.MeanIoU;
disp(['Mean IoU: ', num2str(meanIoU)]);

%% 7. CONFUSION MATRIX

figure;
confusionchart(metrics.ConfusionMatrix.Variables);
title('Confusion Matrix');

%% 8. IOU DISTRIBUTION

figure;
histogram(metrics.ImageMetrics.MeanIoU);
title('Mean IoU Distribution per Image');
xlabel('IoU');
ylabel('Frequency');

%% 9. OPTIONAL: SHOW WORST / BEST CASES

[sortedIoU, idx] = sort(metrics.ImageMetrics.MeanIoU);

% Worst image
worstIdx = idx(1);

I = readimage(imds, worstIdx);
GT = readimage(pxds, worstIdx);
pred = semanticseg(I, net);

figure;
subplot(1,3,1), imshow(I), title('Worst Image')
subplot(1,3,2), imshow(labeloverlay(I, GT)), title('Ground Truth')
subplot(1,3,3), imshow(labeloverlay(I, pred)), title('Prediction')

% Best image
bestIdx = idx(end);

I = readimage(imds, bestIdx);
GT = readimage(pxds, bestIdx);
pred = semanticseg(I, net);

figure;
subplot(1,3,1), imshow(I), title('Best Image')
subplot(1,3,2), imshow(labeloverlay(I, GT)), title('Ground Truth')
subplot(1,3,3), imshow(labeloverlay(I, pred)), title('Prediction')