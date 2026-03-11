%% =========================================================
%  TASK 3: Image Enhancement – Point Processing
%  Project: Human Detection Using Image Processing
%  Vidyalankar Institute of Technology | MVRP Lab Week 3
%  =========================================================
%  Concepts: Brightness/Contrast, Negative Image,
%            Log & Power Law (Gamma) Transformation
% ==========================================================

clc; clear; close all;

%% --- Load Image ---
% Replace 'human.jpg' with your actual image filename.
% Place the image in the same folder as this script.
imgPath = 'human.jpg';

if ~isfile(imgPath)
    % Create a synthetic placeholder if no image is available
    fprintf('[INFO] Image not found. Using synthetic test image.\n');
    img = createSyntheticHuman();
else
    img = imread(imgPath);
end

img = im2double(img);   % Normalize to [0, 1] for processing
imgGray = rgb2gray(img);

fprintf('=== Task 3: Image Enhancement – Point Processing ===\n');
fprintf('Image Size : %d x %d x %d\n', size(img,1), size(img,2), size(img,3));
fprintf('Data Type  : double (normalized 0-1)\n\n');

%% --- 1. Brightness & Contrast Adjustment ---
alpha = 1.5;    % Contrast factor  (>1 increases contrast)
beta  = 0.1;    % Brightness offset (positive = brighter)

imgBrightContrast = img * alpha + beta;
imgBrightContrast = min(max(imgBrightContrast, 0), 1);  % Clamp to [0,1]

fprintf('Brightness & Contrast:\n');
fprintf('  Alpha (contrast) = %.2f | Beta (brightness) = %.2f\n', alpha, beta);

%% --- 2. Negative Image ---
imgNegative = 1 - img;

fprintf('Negative Image: pixel = 1 - original_pixel\n');

%% --- 3. Log Transformation ---
c_log = 1 / log(1 + max(imgGray(:)));
imgLog = c_log * log(1 + imgGray);
imgLog = mat2gray(imgLog);  % Normalize output

fprintf('Log Transform : s = c * log(1 + r)\n');

%% --- 4. Power Law (Gamma) Transformation ---
gamma_dark  = 0.4;   % gamma < 1 → brightens dark regions
gamma_light = 2.5;   % gamma > 1 → darkens bright regions

imgGammaDark  = imgGray .^ gamma_dark;
imgGammaLight = imgGray .^ gamma_light;

fprintf('Gamma Transform: s = r^gamma\n');
fprintf('  Gamma Dark  = %.2f (enhances shadows – useful in low-light human detection)\n', gamma_dark);
fprintf('  Gamma Light = %.2f (compresses highlights)\n\n', gamma_light);

%% --- Display Results ---
figure('Name','Task 3 – Point Processing','NumberTitle','off','Color','w');

subplot(2,4,1); imshow(img);          title('Original RGB');
subplot(2,4,2); imshow(imgGray);      title('Grayscale');
subplot(2,4,3); imshow(imgBrightContrast); title(sprintf('Contrast (α=%.1f, β=%.1f)',alpha,beta));
subplot(2,4,4); imshow(imgNegative);  title('Negative Image');
subplot(2,4,5); imshow(imgLog);       title('Log Transform');
subplot(2,4,6); imshow(imgGammaDark); title(sprintf('Gamma = %.1f (Dark↑)',gamma_dark));
subplot(2,4,7); imshow(imgGammaLight);title(sprintf('Gamma = %.1f (Light↑)',gamma_light));
subplot(2,4,8); axis off;
text(0.1,0.6,'Point Processing\nSummary:','FontSize',11,'FontWeight','bold');
text(0.1,0.3,sprintf('Contrast α=%.1f β=%.1f\nGamma=%.1f / %.1f',alpha,beta,gamma_dark,gamma_light),'FontSize',9);

sgtitle('Task 3 – Image Enhancement: Point Processing','FontSize',13,'FontWeight','bold');

%% --- Save Output ---
outputDir = 'outputs';
if ~exist(outputDir, 'dir'), mkdir(outputDir); end
saveas(gcf, fullfile(outputDir,'Task3_PointProcessing.png'));
fprintf('[Saved] outputs/Task3_PointProcessing.png\n');

%% --- Observations ---
fprintf('\n--- OBSERVATIONS ---\n');
fprintf('1. Brightness/Contrast adjustment (linear): useful for normalising varying lighting.\n');
fprintf('2. Negative image highlights dark objects on bright backgrounds.\n');
fprintf('3. Log transform expands low-intensity pixels → better skin detail in shadows.\n');
fprintf('4. Gamma < 1 brings out detail in dark areas (useful for night-time human detection).\n');
fprintf('5. Gamma > 1 suppresses over-exposed regions.\n');

%% =========================================================
%  HELPER: Synthetic Human Image Generator
% ==========================================================
function img = createSyntheticHuman()
    img = zeros(300, 200, 3, 'uint8');
    img(:,:,:) = 50;             % Dark background

    % Body (torso) - skin-like color
    img(100:220, 70:130, 1) = 220;
    img(100:220, 70:130, 2) = 160;
    img(100:220, 70:130, 3) = 120;

    % Head
    img(50:100, 75:125, 1) = 220;
    img(50:100, 75:125, 2) = 160;
    img(50:100, 75:125, 3) = 120;

    % Arms
    img(110:190, 40:72, 1) = 210;
    img(110:190, 40:72, 2) = 155;
    img(110:190, 40:72, 3) = 115;

    img(110:190, 128:160, 1) = 210;
    img(110:190, 128:160, 2) = 155;
    img(110:190, 128:160, 3) = 115;

    % Legs
    img(218:280, 72:97, 1) = 180;
    img(218:280, 72:97, 2) = 120;
    img(218:280, 72:97, 3) = 90;

    img(218:280, 103:128, 1) = 180;
    img(218:280, 103:128, 2) = 120;
    img(218:280, 103:128, 3) = 90;
end
