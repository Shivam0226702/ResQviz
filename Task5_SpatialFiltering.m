%% =========================================================
%  TASK 5: Spatial Filtering & Noise Removal
%  Project: Human Detection Using Image Processing
%  Vidyalankar Institute of Technology | MVRP Lab Week 5
%  =========================================================
%  Concepts: Gaussian noise, Salt & Pepper noise,
%            Mean filter, Gaussian filter, Median filter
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

imgGray = im2double(rgb2gray(img));

fprintf('=== Task 5: Spatial Filtering & Noise Removal ===\n');
fprintf('Original Image Size: %d x %d\n\n', size(imgGray,1), size(imgGray,2));

%% --- 1. Add Noise ---

% Gaussian Noise
imgGaussNoise = imnoise(imgGray, 'gaussian', 0, 0.01);  % mean=0, variance=0.01

% Salt & Pepper Noise
imgSPNoise = imnoise(imgGray, 'salt & pepper', 0.05);   % 5% density

fprintf('Noise Added:\n');
fprintf('  Gaussian Noise  – Variance = 0.01\n');
fprintf('  Salt & Pepper   – Density  = 5%%\n\n');

%% --- 2. Apply Filters ---

% Mean Filter (3x3 averaging kernel)
kernelMean = fspecial('average', [3 3]);
imgMeanFiltered_G  = imfilter(imgGaussNoise, kernelMean, 'replicate');
imgMeanFiltered_SP = imfilter(imgSPNoise,    kernelMean, 'replicate');

% Gaussian Filter (5x5, sigma=1.5)
kernelGauss = fspecial('gaussian', [5 5], 1.5);
imgGaussFiltered_G  = imfilter(imgGaussNoise, kernelGauss, 'replicate');
imgGaussFiltered_SP = imfilter(imgSPNoise,    kernelGauss, 'replicate');

% Median Filter (3x3) – best for Salt & Pepper
imgMedianFiltered_G  = medfilt2(imgGaussNoise, [3 3]);
imgMedianFiltered_SP = medfilt2(imgSPNoise,    [3 3]);

%% --- 3. Compute PSNR (Peak Signal-to-Noise Ratio) ---
psnr_gauss_mean   = computePSNR(imgGray, imgMeanFiltered_G);
psnr_gauss_gauss  = computePSNR(imgGray, imgGaussFiltered_G);
psnr_gauss_median = computePSNR(imgGray, imgMedianFiltered_G);

psnr_sp_mean   = computePSNR(imgGray, imgMeanFiltered_SP);
psnr_sp_gauss  = computePSNR(imgGray, imgGaussFiltered_SP);
psnr_sp_median = computePSNR(imgGray, imgMedianFiltered_SP);

%% --- Display: Gaussian Noise ---
figure('Name','Task 5 – Gaussian Noise Filtering','NumberTitle','off','Color','w',...
       'Position',[50 50 1100 500]);
subplot(1,5,1); imshow(imgGray);              title('Original');
subplot(1,5,2); imshow(imgGaussNoise);        title('+ Gaussian Noise');
subplot(1,5,3); imshow(imgMeanFiltered_G);    title(sprintf('Mean Filter\nPSNR=%.1fdB',psnr_gauss_mean));
subplot(1,5,4); imshow(imgGaussFiltered_G);   title(sprintf('Gaussian Filter\nPSNR=%.1fdB',psnr_gauss_gauss));
subplot(1,5,5); imshow(imgMedianFiltered_G);  title(sprintf('Median Filter\nPSNR=%.1fdB',psnr_gauss_median));
sgtitle('Task 5 – Filtering Gaussian Noise','FontSize',12,'FontWeight','bold');

outputDir = 'outputs';
if ~exist(outputDir,'dir'), mkdir(outputDir); end
saveas(gcf, fullfile(outputDir,'Task5_GaussianNoiseFiltering.png'));

%% --- Display: Salt & Pepper Noise ---
figure('Name','Task 5 – S&P Noise Filtering','NumberTitle','off','Color','w',...
       'Position',[50 600 1100 500]);
subplot(1,5,1); imshow(imgGray);              title('Original');
subplot(1,5,2); imshow(imgSPNoise);           title('+ Salt & Pepper');
subplot(1,5,3); imshow(imgMeanFiltered_SP);   title(sprintf('Mean Filter\nPSNR=%.1fdB',psnr_sp_mean));
subplot(1,5,4); imshow(imgGaussFiltered_SP);  title(sprintf('Gaussian Filter\nPSNR=%.1fdB',psnr_sp_gauss));
subplot(1,5,5); imshow(imgMedianFiltered_SP); title(sprintf('Median Filter\nPSNR=%.1fdB',psnr_sp_median));
sgtitle('Task 5 – Filtering Salt & Pepper Noise','FontSize',12,'FontWeight','bold');

saveas(gcf, fullfile(outputDir,'Task5_SaltPepperFiltering.png'));
fprintf('[Saved] outputs/Task5_*.png\n');

%% --- Performance Comparison Table ---
fprintf('\n--- FILTER PERFORMANCE COMPARISON (PSNR in dB) ---\n');
fprintf('%-18s %-18s %-18s\n','Filter','Gaussian Noise','Salt & Pepper');
fprintf('%-18s %-18.2f %-18.2f\n','Mean Filter',   psnr_gauss_mean,   psnr_sp_mean);
fprintf('%-18s %-18.2f %-18.2f\n','Gaussian Filter',psnr_gauss_gauss, psnr_sp_gauss);
fprintf('%-18s %-18.2f %-18.2f\n','Median Filter', psnr_gauss_median, psnr_sp_median);

fprintf('\nKey Insight for Human Detection:\n');
fprintf('  - Gaussian filter is best for Gaussian noise (smooths skin region).\n');
fprintf('  - Median filter is best for Salt & Pepper (preserves skin boundary edges).\n');
fprintf('  - Pre-filtering improves HSV skin segmentation in next tasks.\n');

%% --- Helper Functions ---
function p = computePSNR(original, filtered)
    mse = mean((double(original(:)) - double(filtered(:))).^2);
    if mse == 0, p = Inf; return; end
    p = 10 * log10(1^2 / mse);
end

function img = createSyntheticHuman()
    img = zeros(300,200,3,'uint8'); img(:,:,:) = 50;
    img(100:220,70:130,1)=220; img(100:220,70:130,2)=160; img(100:220,70:130,3)=120;
    img(50:100,75:125,1)=220;  img(50:100,75:125,2)=160;  img(50:100,75:125,3)=120;
    img(110:190,40:72,1)=210;  img(110:190,40:72,2)=155;  img(110:190,40:72,3)=115;
    img(110:190,128:160,1)=210;img(110:190,128:160,2)=155;img(110:190,128:160,3)=115;
    img(218:280,72:97,1)=180;  img(218:280,72:97,2)=120;  img(218:280,72:97,3)=90;
    img(218:280,103:128,1)=180;img(218:280,103:128,2)=120;img(218:280,103:128,3)=90;
end
