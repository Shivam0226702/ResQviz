%% =========================================================
%  TASK 9: Object Detection & Contour Analysis
%  Project: Human Detection Using Image Processing
%  Vidyalankar Institute of Technology | MVRP Lab Week 9
%  =========================================================
%  Concepts: Connected component analysis, regionprops,
%            Bounding boxes, Area, Perimeter, Centroid
% ==========================================================

clc; clear; close all;

%% --- Load Refined Mask (from Task 8) or recompute ---
outputDir = 'outputs';
maskFile  = fullfile(outputDir, 'refinedMask.mat');

if isfile(maskFile)
    load(maskFile, 'maskPipeline', 'img');
    finalMask = maskPipeline;
    fprintf('[Loaded] Refined mask from Task 8 output.\n');
else
    fprintf('[INFO] Task 8 output not found. Recomputing...\n');
    imgPath = 'human.jpg';
    if ~isfile(imgPath)
        img = createSyntheticHuman();
    else
        img = imread(imgPath);
    end
    imgHSV = rgb2hsv(img);
    H=imgHSV(:,:,1); S=imgHSV(:,:,2); V=imgHSV(:,:,3);
    skinMask=(H>=0.0)&(H<=0.10)&(S>=0.15)&(S<=0.90)&(V>=0.20);
    finalMask = imopen(skinMask,strel('disk',3));
    finalMask = imclose(finalMask,strel('disk',12));
    finalMask = imfill(finalMask,'holes');
    finalMask = imerode(finalMask,strel('disk',3));
end

fprintf('=== Task 9: Object Detection & Contour Analysis ===\n\n');

%% =========================================================
%  STEP 1: Connected Component Analysis (CCA)
% ==========================================================
% Label connected regions in the binary mask
[labeledImg, numComponents] = bwlabel(finalMask, 8);  % 8-connectivity

fprintf('Connected Components found: %d\n', numComponents);

%% =========================================================
%  STEP 2: Extract Region Properties using regionprops
% ==========================================================
stats = regionprops(labeledImg, ...
    'Area', ...            % Number of pixels in region
    'Perimeter', ...       % Boundary length
    'BoundingBox', ...     % [x, y, width, height]
    'Centroid', ...        % [x, y] center of mass
    'MajorAxisLength', ... % Long axis length
    'MinorAxisLength', ... % Short axis length
    'Eccentricity', ...    % 0=circle, 1=line
    'Extent', ...          % Area / BoundingBox area
    'Solidity');           % Area / ConvexArea

%% =========================================================
%  STEP 3: Filter Regions – Keep only Human-Sized Blobs
%  Heuristics:
%    - Minimum area threshold (discard tiny noise)
%    - Aspect ratio check (human body is taller than wide)
%    - Extent filter (avoid very sparse blobs)
% ==========================================================
imgArea = size(finalMask,1) * size(finalMask,2);
minArea = imgArea * 0.005;   % At least 0.5% of image area

humanRegions = [];
humanIdx = [];

for i = 1:numComponents
    a  = stats(i).Area;
    bb = stats(i).BoundingBox;  % [x, y, w, h]
    w  = bb(3);
    h  = bb(4);

    if w == 0, continue; end
    aspectRatio = h / w;           % Humans are taller

    if a > minArea && aspectRatio > 0.8   % Body aspect > 0.8
        humanRegions = [humanRegions; stats(i)]; %#ok<AGROW>
        humanIdx(end+1) = i; %#ok<AGROW>
    end
end

fprintf('Regions after human-size filtering: %d\n\n', numel(humanIdx));

%% =========================================================
%  STEP 4: Contour Detection
% ==========================================================
imgBoundaries = img;
boundaries = bwboundaries(finalMask, 8, 'noholes');

%% =========================================================
%  STEP 5: Annotate Image with Bounding Boxes & Labels
% ==========================================================
imgAnnotated = img;

figure('Name','Task 9 – Object Detection','NumberTitle','off','Color','w',...
       'Position',[50 50 1300 700]);

%--- Show bounding boxes ---
subplot(1,3,1);
imshow(img); hold on;
title('Original Image');

subplot(1,3,2);
imshow(img); hold on;
% Draw all contours
for k = 1:length(boundaries)
    b = boundaries{k};
    plot(b(:,2), b(:,1), 'y-', 'LineWidth', 1.2);
end
title('All Contours (Yellow)');

subplot(1,3,3);
imshow(img); hold on;
humanCount = 0;

for i = 1:numel(humanIdx)
    r  = humanRegions(i);
    bb = r.BoundingBox;
    cx = r.Centroid(1);
    cy = r.Centroid(2);

    % Color bounding box: green for likely human
    rectangle('Position', bb, 'EdgeColor', [0 1 0], 'LineWidth', 2.5);

    % Mark centroid
    plot(cx, cy, 'r+', 'MarkerSize', 12, 'LineWidth', 2);

    humanCount = humanCount + 1;
    label = sprintf('H%d\nA=%.0f', humanCount, r.Area);
    text(bb(1)+3, bb(2)+12, label, 'Color','yellow', 'FontSize',8,...
         'FontWeight','bold', 'BackgroundColor',[0 0 0 0.4]);
end

if humanCount > 0
    text(10, 20, sprintf('HUMAN DETECTED: %d region(s)', humanCount),...
         'Color','lime','FontSize',11,'FontWeight','bold',...
         'BackgroundColor',[0 0 0 0.5]);
else
    text(10, 20, 'NO HUMAN DETECTED',...
         'Color','red','FontSize',11,'FontWeight','bold',...
         'BackgroundColor',[0 0 0 0.5]);
end

title(sprintf('Detected Human Regions: %d', humanCount));

sgtitle('Task 9 – Object Detection & Contour Analysis',...
        'FontSize',12,'FontWeight','bold');

if ~exist(outputDir,'dir'), mkdir(outputDir); end
saveas(gcf, fullfile(outputDir,'Task9_ObjectDetection.png'));
fprintf('[Saved] outputs/Task9_ObjectDetection.png\n');

%% --- Feature Tables ---
fprintf('\n--- FEATURE TABLE: All Candidate Regions ---\n');
fprintf('%-6s %-10s %-12s %-12s %-14s %-14s %-12s %-10s\n',...
    'RegID','Area','Perimeter','Centroid-X','Centroid-Y','BBox(W x H)','AspectRatio','Solidity');

for i = 1:numComponents
    s  = stats(i);
    bb = s.BoundingBox;
    ar = bb(4) / max(bb(3),1);
    fprintf('%-6d %-10.0f %-12.1f %-12.1f %-14.1f %-14s %-12.2f %-10.3f\n',...
        i, s.Area, s.Perimeter, s.Centroid(1), s.Centroid(2),...
        sprintf('%.0fx%.0f', bb(3), bb(4)), ar, s.Solidity);
end

fprintf('\n--- HUMAN CANDIDATE REGIONS ---\n');
if isempty(humanRegions)
    fprintf('No human-sized regions found. Try adjusting HSV thresholds.\n');
else
    fprintf('%-6s %-10s %-12s %-14s %-14s %-12s %-12s\n',...
        'No.','Area','Perimeter','Centroid-X','Centroid-Y','Eccentricity','Extent');
    for i = 1:numel(humanRegions)
        r = humanRegions(i);
        fprintf('%-6d %-10.0f %-12.1f %-14.1f %-14.1f %-12.4f %-12.4f\n',...
            i, r.Area, r.Perimeter, r.Centroid(1), r.Centroid(2),...
            r.Eccentricity, r.Extent);
    end
end

%% --- Save human detection result ---
humanDetected = humanCount > 0;
save(fullfile(outputDir,'detectionResult.mat'), ...
    'humanRegions', 'humanDetected', 'humanCount', 'img', 'finalMask');
fprintf('\nHuman Detected: %s\n', string(humanDetected));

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
