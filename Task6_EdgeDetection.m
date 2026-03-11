%% =========================================================
%  TASK 6: Edge Detection & Feature Extraction
%  Project: Human Detection Using Image Processing
%  Vidyalankar Institute of Technology | MVRP Lab Week 6
%  =========================================================
%  Concepts: Sobel, Prewitt, Canny edge detectors
%            Applied to detect human body boundaries
% ==========================================================

clc; clear; close all;

%% --- Load Image ---
imgPath = 'human.jpg';
if ~isfile(imgPath)
    fprintf('[INFO] Image not found. Using synthetic test image.\n');
    img = createSyntheticHuman();
else
    img = imread(imgPath);
end

% Pre-process: denoise before edge detection
imgGray = im2double(rgb2gray(img));
imgGray = imgaussfilt(imgGray, 1.0);   % Light Gaussian smoothing

fprintf('=== Task 6: Edge Detection & Feature Extraction ===\n');
fprintf('Input: Grayscale + Gaussian pre-smoothed (sigma=1.0)\n\n');

%% --- 1. Sobel Edge Detector ---
% Sobel uses 3x3 kernels that approximate the gradient
sobelX = [-1 0 1; -2 0 2; -1 0 1];  % Horizontal gradient
sobelY = [-1 -2 -1; 0 0 0; 1 2 1];  % Vertical gradient

Gx = imfilter(imgGray, sobelX, 'replicate');
Gy = imfilter(imgGray, sobelY, 'replicate');
imgSobel = sqrt(Gx.^2 + Gy.^2);
imgSobel = mat2gray(imgSobel);

% Threshold Sobel output
threshSobel = 0.1;
imgSobelBin = imgSobel > threshSobel;

%% --- 2. Prewitt Edge Detector ---
prewittX = [-1 0 1; -1 0 1; -1 0 1];
prewittY = [-1 -1 -1; 0 0 0; 1 1 1];

Px = imfilter(imgGray, prewittX, 'replicate');
Py = imfilter(imgGray, prewittY, 'replicate');
imgPrewitt = sqrt(Px.^2 + Py.^2);
imgPrewitt = mat2gray(imgPrewitt);

threshPrewitt = 0.1;
imgPrewittBin = imgPrewitt > threshPrewitt;

%% --- 3. Canny Edge Detector ---
% Canny: multi-stage algorithm with non-maximum suppression & hysteresis
% Best for detecting fine human body outlines
lowThresh  = 0.05;
highThresh = 0.15;
imgCanny = edge(imgGray, 'canny', [lowThresh highThresh]);

%% --- Compute Edge Pixel Density ---
densitySobel   = sum(imgSobelBin(:))   / numel(imgSobelBin)   * 100;
densityPrewitt = sum(imgPrewittBin(:)) / numel(imgPrewittBin) * 100;
densityCanny   = sum(imgCanny(:))      / numel(imgCanny)      * 100;

fprintf('Edge Pixel Density:\n');
fprintf('  Sobel   : %.2f%%\n', densitySobel);
fprintf('  Prewitt : %.2f%%\n', densityPrewitt);
fprintf('  Canny   : %.2f%%\n\n', densityCanny);

%% --- Sobel Gradient Direction Map ---
angleMap = atan2d(Gy, Gx);   % Gradient direction in degrees

%% --- Display Results ---
figure('Name','Task 6 – Edge Detection','NumberTitle','off','Color','w',...
       'Position',[50 50 1200 700]);

subplot(2,4,1); imshow(img);                  title('Original RGB');
subplot(2,4,2); imshow(imgGray);              title('Grayscale (Smoothed)');
subplot(2,4,3); imshow(imgSobel,[]);          title('Sobel Gradient Map');
subplot(2,4,4); imshow(imgSobelBin);          title(sprintf('Sobel Binary (T=%.2f)',threshSobel));
subplot(2,4,5); imshow(imgPrewitt,[]);        title('Prewitt Gradient Map');
subplot(2,4,6); imshow(imgPrewittBin);        title(sprintf('Prewitt Binary (T=%.2f)',threshPrewitt));
subplot(2,4,7); imshow(imgCanny);             title(sprintf('Canny [%.2f, %.2f]',lowThresh,highThresh));
subplot(2,4,8); imshow(mat2gray(angleMap));   title('Gradient Direction (Sobel)');

sgtitle('Task 6 – Edge Detection for Human Body Boundary Extraction',...
        'FontSize',12,'FontWeight','bold');

outputDir = 'outputs';
if ~exist(outputDir,'dir'), mkdir(outputDir); end
saveas(gcf, fullfile(outputDir,'Task6_EdgeDetection.png'));
fprintf('[Saved] outputs/Task6_EdgeDetection.png\n');

%% --- Evaluation Table ---
fprintf('\n--- EVALUATION TABLE ---\n');
fprintf('%-12s %-15s %-15s %-20s %-20s\n',...
    'Detector','Edge Density(%)','Noise Sensitivity','Thin Edges','Human Detection Suitability');
fprintf('%-12s %-15.2f %-15s %-20s %-20s\n',...
    'Sobel',  densitySobel,  'Medium','No','Good (fast, body outline)');
fprintf('%-12s %-15.2f %-15s %-20s %-20s\n',...
    'Prewitt',densityPrewitt,'Low-Medium','No','Good (similar to Sobel)');
fprintf('%-12s %-15.2f %-15s %-20s %-20s\n',...
    'Canny',  densityCanny,  'Low','Yes','Best (precise body boundary)');

fprintf('\nConclusion: Canny is preferred for human detection due to\n');
fprintf('precise, thin edges and hysteresis thresholding.\n');

%% --- Helper ---
function img = createSyntheticHuman()
    img = zeros(300,200,3,'uint8'); img(:,:,:)=50;
    img(100:220,70:130,1)=220; img(100:220,70:130,2)=160; img(100:220,70:130,3)=120;
    img(50:100,75:125,1)=220;  img(50:100,75:125,2)=160;  img(50:100,75:125,3)=120;
    img(110:190,40:72,1)=210;  img(110:190,40:72,2)=155;  img(110:190,40:72,3)=115;
    img(110:190,128:160,1)=210;img(110:190,128:160,2)=155;img(110:190,128:160,3)=115;
    img(218:280,72:97,1)=180;  img(218:280,72:97,2)=120;  img(218:280,72:97,3)=90;
    img(218:280,103:128,1)=180;img(218:280,103:128,2)=120;img(218:280,103:128,3)=90;
end
