%% =========================================================
%  TASK 12: Integrated Human Detection System
%  Project: Human Detection Using Image Processing
%  Vidyalankar Institute of Technology | MVRP Lab Week 12
%  =========================================================
%  Full pipeline from raw image to human detection output
%  All 7 required concepts integrated in one script
% ==========================================================
%
%  Pipeline Overview:
%  [Image Input]
%       ↓
%  [Task 3] Point Processing Enhancement
%       ↓
%  [Task 4] Histogram Equalization (CLAHE)
%       ↓
%  [Task 5] Gaussian Denoising
%       ↓
%  [Task 6] Edge Detection (Canny)
%       ↓
%  [Task 7] RGB→HSV + Skin Color Thresholding → Binary Mask
%       ↓
%  [Task 8] Morphological Refinement (Open→Close→Fill)
%       ↓
%  [Task 9] Connected Component Analysis + regionprops
%       ↓
%  [Task 11] Bounding Boxes + Coordinates + Robot Response
%
% ==========================================================

clc; clear; close all;
tic;

fprintf('╔══════════════════════════════════════════════════╗\n');
fprintf('║  HUMAN DETECTION USING IMAGE PROCESSING          ║\n');
fprintf('║  Vidyalankar Institute of Technology             ║\n');
fprintf('║  MVRP Lab – Integrated Pipeline                  ║\n');
fprintf('╚══════════════════════════════════════════════════╝\n\n');

%% =========================================================
%  CONFIGURATION – Tune these for your dataset
% ==========================================================
cfg.imgPath       = 'human.jpg';   % Input image path
cfg.outputDir     = 'outputs';     % Output folder
cfg.H_min = 0.0;  cfg.H_max = 0.10;   % HSV Hue range   for skin
cfg.S_min = 0.15; cfg.S_max = 0.90;   % HSV Saturation  for skin
cfg.V_min = 0.20; cfg.V_max = 1.00;   % HSV Value       for skin
cfg.minAreaFrac   = 0.005;         % Min region area as fraction of image
cfg.aspectMin     = 0.8;           % Min height/width ratio for human
cfg.workspaceW_mm = 1000;          % Real-world workspace width (mm)
cfg.workspaceH_mm = 1000;          % Real-world workspace height (mm)

if ~exist(cfg.outputDir,'dir'), mkdir(cfg.outputDir); end

%% =========================================================
%  STEP 0: Load Image
% ==========================================================
if ~isfile(cfg.imgPath)
    fprintf('[INFO] Image "%s" not found. Using built-in synthetic image.\n\n', cfg.imgPath);
    img = createSyntheticHuman();
else
    img = imread(cfg.imgPath);
    fprintf('[OK] Loaded: %s  (%d x %d x %d)\n\n', cfg.imgPath, ...
            size(img,1), size(img,2), size(img,3));
end

imgOriginal = img;
[imgH, imgW, ~] = size(img);

%% =========================================================
%  STEP 1: Image Enhancement – Point Processing  (Task 3)
% ==========================================================
fprintf('[Step 1] Point Processing Enhancement...\n');
imgDouble  = im2double(img);
imgEnhanced = imgDouble * 1.3 + 0.05;   % Slight contrast + brightness boost
imgEnhanced = min(max(imgEnhanced, 0), 1);
img = im2uint8(imgEnhanced);

%% =========================================================
%  STEP 2: Histogram Enhancement – CLAHE  (Task 4)
% ==========================================================
fprintf('[Step 2] CLAHE Histogram Enhancement...\n');
imgLAB  = rgb2lab(img);
L = imgLAB(:,:,1) / 100;              % L channel (0-1)
L = adapthisteq(L, 'ClipLimit', 0.02, 'NumTiles', [8 8]);
imgLAB(:,:,1) = L * 100;
imgCLAHE = lab2rgb(imgLAB);
imgCLAHE = im2uint8(mat2gray(imgCLAHE));

%% =========================================================
%  STEP 3: Denoising – Gaussian Filter  (Task 5)
% ==========================================================
fprintf('[Step 3] Gaussian Denoising (sigma=1.0)...\n');
imgDenoised = imgaussfilt(imgCLAHE, 1.0);

%% =========================================================
%  STEP 4: Edge Detection – Canny  (Task 6)
% ==========================================================
fprintf('[Step 4] Canny Edge Detection...\n');
imgGray  = rgb2gray(imgDenoised);
edgeMask = edge(im2double(imgGray), 'canny', [0.05 0.15]);

%% =========================================================
%  STEP 5: RGB → HSV + Skin Color Thresholding  (Task 7)
% ==========================================================
fprintf('[Step 5] HSV Skin Color Segmentation...\n');
imgHSV = rgb2hsv(imgDenoised);
H = imgHSV(:,:,1);
S = imgHSV(:,:,2);
V = imgHSV(:,:,3);

skinMask = (H >= cfg.H_min) & (H <= cfg.H_max) & ...
           (S >= cfg.S_min) & (S <= cfg.S_max) & ...
           (V >= cfg.V_min) & (V <= cfg.V_max);

skinPct = 100 * sum(skinMask(:)) / numel(skinMask);
fprintf('   Skin pixels: %.1f%%\n', skinPct);

%% =========================================================
%  STEP 6: Morphological Refinement  (Task 8)
% ==========================================================
fprintf('[Step 6] Morphological Refinement...\n');
seDisk3  = strel('disk', 3);
seDisk10 = strel('disk', 10);

finalMask = imopen(skinMask, seDisk3);       % Remove noise
finalMask = imclose(finalMask, seDisk10);    % Fill gaps
finalMask = imfill(finalMask, 'holes');      % Fill enclosed holes
finalMask = imerode(finalMask, seDisk3);     % Smooth boundary

refinedPct = 100 * sum(finalMask(:)) / numel(finalMask);
fprintf('   After refinement: %.1f%%\n', refinedPct);

%% =========================================================
%  STEP 7: Connected Component Analysis + regionprops  (Task 9)
% ==========================================================
fprintf('[Step 7] Connected Component Analysis...\n');
[labeledImg, nComp] = bwlabel(finalMask, 8);
fprintf('   Total components: %d\n', nComp);

if nComp == 0
    fprintf('\n⚠ No skin regions found. Try adjusting HSV thresholds in cfg.\n');
    humanDetected = false;
    humanCount = 0;
    humanRegions = [];
else
    stats = regionprops(labeledImg, ...
        'Area','Perimeter','BoundingBox','Centroid',...
        'MajorAxisLength','MinorAxisLength','Eccentricity',...
        'Extent','Solidity','Orientation');

    % Filter for human-like regions
    imgArea = imgH * imgW;
    humanRegions = [];
    for i = 1:nComp
        a  = stats(i).Area;
        bb = stats(i).BoundingBox;
        ar = bb(4) / max(bb(3), 1);   % Aspect ratio h/w
        if a > imgArea * cfg.minAreaFrac && ar >= cfg.aspectMin
            humanRegions = [humanRegions; stats(i)]; %#ok<AGROW>
        end
    end

    humanCount    = numel(humanRegions);
    humanDetected = humanCount > 0;
    fprintf('   Human-sized regions: %d\n', humanCount);
end

%% =========================================================
%  STEP 8: Bounding Boxes + Coordinates  (Task 9, 11)
% ==========================================================
fprintf('[Step 8] Drawing Bounding Boxes & Computing Coordinates...\n');

% Final annotated output image
imgOut = imgOriginal;

for i = 1:humanCount
    r  = humanRegions(i);
    bb = r.BoundingBox;
    cx = r.Centroid(1);
    cy = r.Centroid(2);

    % World coordinates
    worldX = (cx / imgW)        * cfg.workspaceW_mm;
    worldY = ((imgH-cy) / imgH) * cfg.workspaceH_mm;

    % Draw bounding box (insert rectangle manually for compatibility)
    x1 = max(1, round(bb(1)));
    y1 = max(1, round(bb(2)));
    x2 = min(imgW, round(bb(1)+bb(3)));
    y2 = min(imgH, round(bb(2)+bb(4)));
    thickness = 3;

    for t = 0:thickness-1
        if y1+t <= imgH && x1 <= imgW
            imgOut(y1+t, x1:x2, 1) = 0;
            imgOut(y1+t, x1:x2, 2) = 255;
            imgOut(y1+t, x1:x2, 3) = 0;
        end
        if y2-t >= 1 && x1 <= imgW
            imgOut(y2-t, x1:x2, 1) = 0;
            imgOut(y2-t, x1:x2, 2) = 255;
            imgOut(y2-t, x1:x2, 3) = 0;
        end
        if x1+t <= imgW && y1 <= imgH
            imgOut(y1:y2, x1+t, 1) = 0;
            imgOut(y1:y2, x1+t, 2) = 255;
            imgOut(y1:y2, x1+t, 3) = 0;
        end
        if x2-t >= 1 && y1 <= imgH
            imgOut(y1:y2, x2-t, 1) = 0;
            imgOut(y1:y2, x2-t, 2) = 255;
            imgOut(y1:y2, x2-t, 3) = 0;
        end
    end

    fprintf('   [Human %d] Pixel:(%.0f,%.0f)  World:(%.0f,%.0f)mm  Area:%.0f\n',...
        i, cx, cy, worldX, worldY, r.Area);
end

%% =========================================================
%  STEP 9: Final Visualization  (Full Pipeline Dashboard)
% ==========================================================
figure('Name','Task 12 – Integrated Human Detection System',...
       'NumberTitle','off','Color','k',...
       'Position',[30 30 1400 800]);

% ---- Row 1: Processing stages ----
subplot(2,4,1);
imshow(imgOriginal); title('\color{white}1. Original','FontSize',9);
set(gca,'Color','k');

subplot(2,4,2);
imshow(im2uint8(imgEnhanced)); title('\color{white}2. Enhanced (Task 3)','FontSize',9);
set(gca,'Color','k');

subplot(2,4,3);
imshow(imgDenoised); title('\color{white}3. Denoised (Task 5)','FontSize',9);
set(gca,'Color','k');

subplot(2,4,4);
imshow(edgeMask); title('\color{white}4. Canny Edges (Task 6)','FontSize',9);
set(gca,'Color','k');

% ---- Row 2: Segmentation + Result ----
subplot(2,4,5);
imshow(skinMask); title('\color{white}5. Skin Mask (Task 7)','FontSize',9);
set(gca,'Color','k');

subplot(2,4,6);
imshow(finalMask); title('\color{white}6. Refined Mask (Task 8)','FontSize',9);
set(gca,'Color','k');

subplot(2,4,7);
imshow(label2rgb(bwlabel(finalMask,8),'jet','k','shuffle'));
title('\color{white}7. Labelled Regions (Task 9)','FontSize',9);
set(gca,'Color','k');

subplot(2,4,8);
imshow(imgOut); hold on;
% Overlay centroids
for i = 1:humanCount
    cx = humanRegions(i).Centroid(1);
    cy = humanRegions(i).Centroid(2);
    plot(cx, cy, 'r+', 'MarkerSize',15,'LineWidth',2.5);
end

if humanDetected
    statusStr = sprintf('✓ HUMAN DETECTED: %d', humanCount);
    statusClr = [0 1 0];
else
    statusStr = '✗ NO HUMAN DETECTED';
    statusClr = [1 0.3 0.3];
end
text(10, 20, statusStr, 'Color', statusClr, 'FontSize', 11,...
     'FontWeight','bold','BackgroundColor',[0 0 0 0.7]);
title('\color{white}8. Final Detection Output','FontSize',9);
set(gca,'Color','k');

sgtitle('Task 12 – Integrated Human Detection Pipeline',...
        'Color','white','FontSize',14,'FontWeight','bold');

set(gcf,'Color','k');

saveas(gcf, fullfile(cfg.outputDir,'Task12_IntegratedSystem.png'));

%% =========================================================
%  Report Summary
% ==========================================================
elapsed = toc;
fprintf('\n╔══════════════════════════════════════════════════╗\n');
fprintf('║              DETECTION REPORT                    ║\n');
fprintf('╠══════════════════════════════════════════════════╣\n');
fprintf('║  Image           : %-30s║\n', cfg.imgPath);
fprintf('║  Dimensions      : %d x %d pixels             ║\n', imgW, imgH);
fprintf('║  Skin coverage   : %.2f%%                           ║\n', skinPct);
fprintf('║  Human Detected  : %-5s                          ║\n', string(humanDetected));
fprintf('║  Human Count     : %-3d                            ║\n', humanCount);
fprintf('║  Processing Time : %.3f seconds                   ║\n', elapsed);
fprintf('╚══════════════════════════════════════════════════╝\n');

if humanDetected
    fprintf('\nDetected Human Regions:\n');
    fprintf('%-5s %-12s %-12s %-12s %-12s %-10s\n',...
        'No.','Centroid-X','Centroid-Y','BB Width','BB Height','Area');
    for i = 1:humanCount
        r = humanRegions(i);
        bb = r.BoundingBox;
        fprintf('%-5d %-12.1f %-12.1f %-12.1f %-12.1f %-10.0f\n',...
            i, r.Centroid(1), r.Centroid(2), bb(3), bb(4), r.Area);
    end
else
    fprintf('\nTips to improve detection:\n');
    fprintf('  1. Adjust H_max (try 0.12-0.15 for darker skin tones).\n');
    fprintf('  2. Lower S_min (try 0.10) for pale skin.\n');
    fprintf('  3. Use a brighter/higher contrast image.\n');
    fprintf('  4. Ensure human is clearly visible in frame.\n');
end

fprintf('\n[Saved] %s/Task12_IntegratedSystem.png\n', cfg.outputDir);
fprintf('[Done] Human Detection Pipeline Complete.\n');

%% =========================================================
%  HELPER: Synthetic Human Image
% ==========================================================
function img = createSyntheticHuman()
    img = zeros(400, 280, 3, 'uint8');
    img(:,:,:) = 40;  % Dark grey background

    % Clothing (torso) – blue shirt
    img(130:270, 80:195, 1) = 60;
    img(130:270, 80:195, 2) = 100;
    img(130:270, 80:195, 3) = 200;

    % Head – skin tone
    img(40:125, 95:180, 1)  = 215;
    img(40:125, 95:180, 2)  = 155;
    img(40:125, 95:180, 3)  = 110;

    % Face features
    img(70:85, 115:130, 1)  = 50;  img(70:85, 115:130, 2)  = 35;  img(70:85, 115:130, 3)  = 30; % L eye
    img(70:85, 148:163, 1)  = 50;  img(70:85, 148:163, 2)  = 35;  img(70:85, 148:163, 3)  = 30; % R eye
    img(100:110, 125:153, 1)= 180; img(100:110, 125:153, 2)= 80;  img(100:110, 125:153, 3)= 80; % mouth

    % Arms – skin tone
    img(135:240, 40:82, 1)  = 210; img(135:240, 40:82, 2)  = 150; img(135:240, 40:82, 3)  = 108;
    img(135:240, 193:235, 1)= 210; img(135:240, 193:235, 2)= 150; img(135:240, 193:235, 3)= 108;

    % Hands
    img(238:265, 35:80, 1)  = 210; img(238:265, 35:80, 2)  = 150; img(238:265, 35:80, 3)  = 108;
    img(238:265, 195:240, 1)= 210; img(238:265, 195:240, 2)= 150; img(238:265, 195:240, 3)= 108;

    % Legs – dark trousers
    img(268:370, 82:130, 1) = 50;  img(268:370, 82:130, 2)  = 50;  img(268:370, 82:130, 3)  = 80;
    img(268:370, 145:193, 1)= 50;  img(268:370, 145:193, 2) = 50;  img(268:370, 145:193, 3) = 80;

    % Shoes
    img(368:390, 78:135, 1) = 30;  img(368:390, 78:135, 2)  = 20;  img(368:390, 78:135, 3)  = 20;
    img(368:390, 140:198, 1)= 30;  img(368:390, 140:198, 2) = 20;  img(368:390, 140:198, 3) = 20;
end
