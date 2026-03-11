%% =========================================================
%  TASK 7: Image Segmentation – Skin Color Detection
%  Project: Human Detection Using Image Processing
%  Vidyalankar Institute of Technology | MVRP Lab Week 7
%  =========================================================
%  Concepts: RGB→HSV conversion, HSV skin thresholding,
%            Global thresholding, Adaptive thresholding,
%            K-means clustering for skin region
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

fprintf('=== Task 7: Image Segmentation – Skin Detection via HSV ===\n');
fprintf('Image Size: %d x %d x %d\n\n', size(img,1), size(img,2), size(img,3));

%% =========================================================
%  STEP 1: RGB → HSV Conversion
% ==========================================================
imgHSV = rgb2hsv(img);   % MATLAB: H[0-1], S[0-1], V[0-1]

H = imgHSV(:,:,1);       % Hue channel
S = imgHSV(:,:,2);       % Saturation channel
V = imgHSV(:,:,3);       % Value (brightness) channel

fprintf('HSV Channel Ranges (normalized 0-1):\n');
fprintf('  Hue        : Min=%.4f  Max=%.4f\n', min(H(:)), max(H(:)));
fprintf('  Saturation : Min=%.4f  Max=%.4f\n', min(S(:)), max(S(:)));
fprintf('  Value      : Min=%.4f  Max=%.4f\n\n', min(V(:)), max(V(:)));

%% =========================================================
%  STEP 2: HSV Skin Color Thresholding
%  Reference: Human skin in HSV lies approximately in:
%    H: 0.0 – 0.1  (reddish-yellow hues)
%    S: 0.15 – 0.9 (moderate to high saturation)
%    V: 0.2 – 1.0  (not too dark)
% ==========================================================

% --- Threshold Values (tunable) ---
H_min = 0.0;   H_max = 0.10;
S_min = 0.15;  S_max = 0.90;
V_min = 0.20;  V_max = 1.00;

% Create binary skin mask
skinMask = (H >= H_min) & (H <= H_max) & ...
           (S >= S_min) & (S <= S_max) & ...
           (V >= V_min) & (V <= V_max);

fprintf('HSV Skin Threshold:\n');
fprintf('  Hue       : [%.2f, %.2f]\n', H_min, H_max);
fprintf('  Saturation: [%.2f, %.2f]\n', S_min, S_max);
fprintf('  Value     : [%.2f, %.2f]\n\n', V_min, V_max);

skinPixels = sum(skinMask(:));
totalPixels = numel(skinMask);
fprintf('  Skin pixels detected: %d / %d (%.1f%%)\n\n',...
        skinPixels, totalPixels, 100*skinPixels/totalPixels);

%% =========================================================
%  STEP 3: Global Thresholding (Otsu's Method on Grayscale)
% ==========================================================
imgGray = rgb2gray(img);
level = graythresh(imgGray);   % Otsu's optimal threshold
imgOtsu = imbinarize(imgGray, level);

fprintf('Global Thresholding (Otsu):\n');
fprintf('  Otsu Threshold level = %.4f (%.1f/255)\n\n', level, level*255);

%% =========================================================
%  STEP 4: Adaptive Thresholding
% ==========================================================
imgAdaptive = imbinarize(imgGray, 'adaptive', 'ForegroundPolarity', 'bright',...
                         'Sensitivity', 0.4);

%% =========================================================
%  STEP 5: K-means Clustering on HSV
% ==========================================================
K = 3;   % Number of clusters (skin, clothes, background)
[rows, cols, ~] = size(img);
pixelData = double(reshape(imgHSV, rows*cols, 3));

% Run k-means
rng(42);  % For reproducibility
[idx, ~] = kmeans(pixelData, K, 'MaxIter', 100, 'Replicates', 3);

kmeansResult = reshape(idx, rows, cols);

% Find which cluster contains most skin-colored pixels
clusterSkinScore = zeros(K,1);
for k = 1:K
    clusterMask = kmeansResult == k;
    hVals = H(clusterMask);
    sVals = S(clusterMask);
    vVals = V(clusterMask);
    skinInCluster = (hVals >= H_min & hVals <= H_max & ...
                     sVals >= S_min & sVals <= S_max & ...
                     vVals >= V_min);
    clusterSkinScore(k) = sum(skinInCluster) / (sum(clusterMask(:)) + eps);
end
[~, skinClusterIdx] = max(clusterSkinScore);
kmeansSkinMask = kmeansResult == skinClusterIdx;

fprintf('K-means Clustering: K=%d\n', K);
for k = 1:K
    marker = '';
    if k == skinClusterIdx, marker = ' ← skin cluster'; end
    fprintf('  Cluster %d : skin-score=%.3f%s\n', k, clusterSkinScore(k), marker);
end
fprintf('\n');

%% --- Apply skin mask as overlay ---
imgSkinOverlay = img;
for c = 1:3
    ch = imgSkinOverlay(:,:,c);
    ch(~skinMask) = uint8(double(ch(~skinMask)) * 0.3);
    imgSkinOverlay(:,:,c) = ch;
end

%% --- Display Results ---
figure('Name','Task 7 – Segmentation','NumberTitle','off','Color','w',...
       'Position',[50 50 1200 750]);

subplot(2,4,1); imshow(img);            title('Original RGB');
subplot(2,4,2); imshow(H,[]);           title('HSV – Hue Channel');
subplot(2,4,3); imshow(S,[]);           title('HSV – Saturation Channel');
subplot(2,4,4); imshow(V,[]);           title('HSV – Value Channel');
subplot(2,4,5); imshow(skinMask);       title('Skin Mask (HSV Threshold)');
subplot(2,4,6); imshow(imgSkinOverlay); title('Skin Region Highlighted');
subplot(2,4,7); imshow(imgAdaptive);    title('Adaptive Threshold (Otsu)');
subplot(2,4,8); imagesc(kmeansResult);  colormap jet; axis image off;
                title(sprintf('K-means (K=%d)',K));
                colorbar;

sgtitle('Task 7 – Image Segmentation: HSV Skin Color Detection',...
        'FontSize',12,'FontWeight','bold');

outputDir = 'outputs';
if ~exist(outputDir,'dir'), mkdir(outputDir); end
saveas(gcf, fullfile(outputDir,'Task7_Segmentation.png'));

% Save skin mask for use in subsequent tasks
save(fullfile(outputDir,'skinMask.mat'), 'skinMask', 'img', 'imgHSV');
fprintf('[Saved] outputs/Task7_Segmentation.png\n');
fprintf('[Saved] outputs/skinMask.mat  (used by Task 8 onwards)\n');

%% --- Parameter Analysis ---
fprintf('\n--- PARAMETER ANALYSIS ---\n');
fprintf('Increasing H_max → detects more orange/yellow tones (more false positives).\n');
fprintf('Decreasing S_min → includes very pale/washed-out skin (noisy backgrounds).\n');
fprintf('Increasing V_min → ignores very dark regions (removes shadowed skin areas).\n');
fprintf('Recommended: tune thresholds per lighting condition of your dataset.\n');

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
