% Improved segmentation model using transfer learning + augmentation
clear; close all; clc;

%% 1. LOAD DATA
imageDir = fullfile('cw_data','images');
labelDir = fullfile('cw_data','segmentation');
imds = imageDatastore(imageDir);

% Class Definitions
classNames = ["background","crop","weed"];
labelIDs = [
    0   0   0;
    0   255 0;
    255 0   0
];
pxds = pixelLabelDatastore(labelDir, classNames, labelIDs);

%% 2. RESIZE
inputSize2D = [483 648];
imds.ReadFcn  = @(x) imresize(imread(x), inputSize2D);
pxds.ReadFcn  = @(x) imresize(imread(x), inputSize2D, 'nearest');

%% 3. TRAIN / VALIDATION SPLIT (40 train, 10 val)

rng(42); % For reproducibility
numImages   = numel(imds.Files);
shuffledIdx = randperm(numImages);

numTrain  = 40;
trainIdx  = shuffledIdx(1:numTrain);
valIdx    = shuffledIdx(numTrain+1:end);

imdsTrain = subset(imds, trainIdx);
pxdsTrain = subset(pxds, trainIdx);
imdsVal   = subset(imds, valIdx);
pxdsVal   = subset(pxds, valIdx);

%% 4. CLASS WEIGHTING (with median frequency)

% Computed on training set only to avoid data leakage
tbl       = countEachLabel(pxdsTrain);
imageFreq = tbl.PixelCount ./ tbl.ImagePixelCount;
classWeights = median(imageFreq) ./ imageFreq;

%% 5. COMBINE + AUGMENT (training only)
trainData     = combine(imdsTrain, pxdsTrain);
augTrainData  = transform(trainData, @augmentData);

% Validation data
valData = combine(imdsVal, pxdsVal);

%% 6. BUILD TRANSFER LEARNING NETWORK (DeepLab v3+ / ResNet-18)
imageSize  = [483 648 3];
numClasses = numel(classNames);
lgraph     = deeplabv3plusLayers(imageSize, numClasses, "resnet18");

% Replace classification layer with median-frequency weighted version
pxLayer = pixelClassificationLayer( ...
    'Name',         'labels', ...
    'Classes',      tbl.Name, ...
    'ClassWeights', classWeights);
lgraph = replaceLayer(lgraph, 'classification', pxLayer);

%% 7. TRAINING OPTIONS
options = trainingOptions('sgdm', ...
    'InitialLearnRate',   1e-4, ...   % lower LR - pretrained backbone
    'MaxEpochs',          50, ...
    'MiniBatchSize',      4, ...
    'Shuffle',            'every-epoch', ...
    'ValidationData',     valData, ...
    'ValidationFrequency', 10, ...
    'ValidationPatience', 6, ...      % early stopping
    'LearnRateSchedule',  'piecewise', ...
    'LearnRateDropPeriod', 10, ...
    'LearnRateDropFactor', 0.5, ...
    'Verbose',            true, ...
    'Plots',              'training-progress');

%% 8. TRAIN NETWORK
net = trainNetwork(augTrainData, lgraph, options);

%% 9. QUICK VISUAL CHECK ON FIRST VALIDATION IMAGE

% Read original for size reference
I_orig = imread(imdsVal.Files{1});
testImage = readimage(imdsVal, 1);
pred = semanticseg(testImage, net);
predFinal = imresize(pred, [size(I_orig,1) size(I_orig,2)], 'nearest');
figure;
imshow(labeloverlay(I_orig, predFinal));
title('Transfer Learning Prediction (val image)');

%% 10. SAVE
save('segmentnet_imp.mat', 'net');
disp('Model saved as segmentnet_imp.mat');

%% ---- AUGMENTATION FUNCTION ----
function dataOut = augmentData(data)
    I = data{1};
    C = data{2};

    % Horizontal flip
    if rand > 0.5
        I = fliplr(I);
        C = fliplr(C);
    end

    % Vertical flip
    if rand > 0.5
        I = flipud(I);
        C = flipud(C);
    end

    % Random rotation ±15 degrees
    angle = (rand * 30) - 15;
    I = imrotate(I, angle, 'bilinear', 'crop');
    C = imrotate(C, angle, 'nearest',  'crop');

    % Colour jitter — only applied to image, never to label
    I = im2double(I);

    % Brightness: additive shift
    brightShift = (rand * 0.2) - 0.1;   % range [-0.1, +0.1]
    I = I + brightShift;

    % Contrast: scale around mean
    contrastFactor = 0.8 + (rand * 0.4); % range [0.8, 1.2]
    meanVal = mean(I(:));
    I = (I - meanVal) * contrastFactor + meanVal;

    % Saturation jitter via HSV
    I = clamp01(I);
    hsv = rgb2hsv(I);
    hsv(:,:,2) = clamp01(hsv(:,:,2) * (0.8 + rand * 0.4)); % saturation ±20%
    I = hsv2rgb(hsv);

    I = clamp01(I);
    I = im2uint8(I);

    dataOut = {I, C};
end

function out = clamp01(x)
    out = max(0, min(1, x));
end