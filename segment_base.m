% Baseline segmentation model for crop vs weed dataset

clear; close all; clc;

%% 1. LOAD DATA

imageDir = fullfile('cw_data','images');
labelDir = fullfile('cw_data','segmentation');
imds = imageDatastore(imageDir);

% Define classes
classNames = ["background","crop","weed"];

% RGB label definitions
labelIDs = [
    0 0 0;      % background (black)
    0 255 0;    % crop (green)
    255 0 0     % weed (red)
];

% Resize images and labels
pxds = pixelLabelDatastore(labelDir, classNames, labelIDs);
inputSize = [648 480]; % Resizes input images to approximately half
imds.ReadFcn = @(x) imresize(imread(x), inputSize);
pxds.ReadFcn = @(x) imresize(imread(x), inputSize, 'nearest');

%% 2. COMBINE DATA

trainingData = combine(imds, pxds);

%% 4. DEFINE NETWORK

inputSize = [648 480 3]; % half resolution
numClasses = numel(classNames);
layers = [
    imageInputLayer(inputSize)

    % Downsampling
    convolution2dLayer(3,32,'Padding',1)
    reluLayer
    maxPooling2dLayer(2,'Stride',2)
    convolution2dLayer(3,32,'Padding',1)
    reluLayer
    maxPooling2dLayer(2,'Stride',2)

    % Upsampling
    transposedConv2dLayer(4,32,'Stride',2,'Cropping',1)
    reluLayer
    transposedConv2dLayer(4,32,'Stride',2,'Cropping',1)
    reluLayer

    % Output
    convolution2dLayer(1,numClasses)
    softmaxLayer
    pixelClassificationLayer
];

%% 5. TRAINING OPTIONS

options = trainingOptions('sgdm', ...
    'InitialLearnRate',1e-3, ...
    'MaxEpochs',20, ...
    'MiniBatchSize',4, ...
    'Verbose',true, ...
    'Plots','training-progress');

%% 6. TRAIN NETWORK

net = trainNetwork(trainingData, layers, options);

%% 7. TEST ON SAMPLE IMAGE

testImage = readimage(imds,1);
pred = semanticseg(testImage, net);
figure;
imshow(labeloverlay(testImage, pred));
title('Prediction');

%% 8. SAVE MODEL

save('segmentnet_base.mat','net');