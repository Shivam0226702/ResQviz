%% =========================================================
%  TASK 11: Vision-Based Robotic Perception
%  Project: Human Detection Using Image Processing
%  Vidyalankar Institute of Technology | MVRP Lab Week 11
%  =========================================================
%  Concepts: Object position (x,y), orientation estimate,
%            Simulate robotic pick / alert location
% ==========================================================

clc; clear; close all;

%% --- Load Detection Result (from Task 9) ---
outputDir = 'outputs';
resultFile = fullfile(outputDir, 'detectionResult.mat');

if isfile(resultFile)
    load(resultFile, 'humanRegions', 'humanDetected', 'humanCount', 'img', 'finalMask');
    fprintf('[Loaded] Detection result from Task 9.\n');
else
    fprintf('[INFO] Task 9 output not found. Recomputing full pipeline...\n');
    imgPath = 'human.jpg';
    if ~isfile(imgPath)
        img = createSyntheticHuman();
    else
        img = imread(imgPath);
    end
    % Run simplified pipeline
    imgHSV = rgb2hsv(img);
    H=imgHSV(:,:,1); S=imgHSV(:,:,2); V=imgHSV(:,:,3);
    skinMask=(H>=0.0)&(H<=0.10)&(S>=0.15)&(S<=0.90)&(V>=0.20);
    finalMask = imopen(skinMask,strel('disk',3));
    finalMask = imclose(finalMask,strel('disk',12));
    finalMask = imfill(finalMask,'holes');

    stats = regionprops(bwlabel(finalMask,8),'Area','BoundingBox','Centroid',...
        'MajorAxisLength','MinorAxisLength','Orientation');
    imgArea = numel(finalMask);
    humanRegions = stats([stats.Area] > imgArea*0.005);
    humanCount   = numel(humanRegions);
    humanDetected = humanCount > 0;
end

fprintf('=== Task 11: Vision-Based Robotic Perception ===\n');
fprintf('Human Detected: %s | Count: %d\n\n', string(humanDetected), humanCount);

%% =========================================================
%  STEP 1: Extract Position & Orientation for Each Region
% ==========================================================
[imgH, imgW, ~] = size(img);

fprintf('--- DETECTED OBJECT PROPERTIES ---\n');
fprintf('%-5s %-12s %-12s %-14s %-14s %-12s %-12s\n',...
    'No.','Centroid-X','Centroid-Y','World-X(mm)','World-Y(mm)','Orient(deg)','Risk Level');

% Assume image represents a 1m x 1m workspace (scalable)
WORKSPACE_W_MM = 1000;
WORKSPACE_H_MM = 1000;

robotData = struct();

for i = 1:humanCount
    r  = humanRegions(i);
    cx = r.Centroid(1);
    cy = r.Centroid(2);

    % Convert pixel to world coordinates (robot workspace)
    worldX = (cx / imgW) * WORKSPACE_W_MM;
    worldY = ((imgH - cy) / imgH) * WORKSPACE_H_MM;  % Flip Y: image top = robot far

    % Orientation: use major axis angle from regionprops
    % (Requires re-running regionprops with Orientation)
    statsAll = regionprops(bwlabel(finalMask,8), 'Area','BoundingBox','Centroid',...
                           'Orientation','MajorAxisLength','MinorAxisLength');
    allAreas = [statsAll.Area];
    [~, sortIdx] = sort(allAreas, 'descend');
    if i <= numel(sortIdx)
        orientDeg = statsAll(sortIdx(i)).Orientation;
    else
        orientDeg = 0;
    end

    % Risk level (proximity to image center → workspace center)
    distToCenter = sqrt((cx - imgW/2)^2 + (cy - imgH/2)^2);
    maxDist = sqrt((imgW/2)^2 + (imgH/2)^2);
    proxRatio = 1 - distToCenter/maxDist;

    if proxRatio > 0.6
        riskLevel = 'HIGH';
    elseif proxRatio > 0.3
        riskLevel = 'MEDIUM';
    else
        riskLevel = 'LOW';
    end

    fprintf('%-5d %-12.1f %-12.1f %-14.1f %-14.1f %-12.1f %-12s\n',...
        i, cx, cy, worldX, worldY, orientDeg, riskLevel);

    robotData(i).pixelX  = cx;
    robotData(i).pixelY  = cy;
    robotData(i).worldX  = worldX;
    robotData(i).worldY  = worldY;
    robotData(i).orient  = orientDeg;
    robotData(i).risk    = riskLevel;
    robotData(i).bb      = humanRegions(i).BoundingBox;
end

%% =========================================================
%  STEP 2: Simulate Robotic Response
% ==========================================================
fprintf('\n--- ROBOTIC RESPONSE SIMULATION ---\n');
if ~humanDetected
    fprintf('STATUS: No human detected. Robot PROCEED.\n');
    robotStatus = 'PROCEED';
else
    hasHigh = any(strcmp({robotData.risk}, 'HIGH'));
    if hasHigh
        fprintf('STATUS: Human in DANGER ZONE. Robot STOP immediately.\n');
        robotStatus = 'STOP';
    else
        fprintf('STATUS: Human nearby. Robot SLOW DOWN and alert.\n');
        robotStatus = 'SLOW';
    end
end

%% =========================================================
%  STEP 3: Annotated Frame with Coordinates
% ==========================================================
figure('Name','Task 11 – Robotic Perception','NumberTitle','off','Color','w',...
       'Position',[50 50 1300 650]);

subplot(1,2,1);
imshow(img); hold on;

% Color-coded bounding boxes by risk
colors = struct('HIGH',[1 0 0],'MEDIUM',[1 0.65 0],'LOW',[0 1 0]);

for i = 1:humanCount
    d  = robotData(i);
    bb = d.bb;
    clr = colors.(d.risk);

    rectangle('Position', bb, 'EdgeColor', clr, 'LineWidth', 2.5);
    plot(d.pixelX, d.pixelY, '+', 'Color', 'white', 'MarkerSize',14,'LineWidth',2);

    % Draw orientation arrow
    arrowLen = min(bb(3), bb(4)) * 0.4;
    dx = arrowLen * cosd(d.orient);
    dy = -arrowLen * sind(d.orient);
    quiver(d.pixelX, d.pixelY, dx, dy, 0, 'Color','cyan','LineWidth',2,...
           'MaxHeadSize',3);

    % Label
    label = sprintf('  H%d [%s]\n  Px(%.0f,%.0f)\n  W(%.0f,%.0f)mm\n  θ=%.1f°',...
        i, d.risk, d.pixelX, d.pixelY, d.worldX, d.worldY, d.orient);
    text(bb(1)+2, bb(2)-5, label, 'Color','yellow','FontSize',7,...
         'FontWeight','bold','BackgroundColor',[0 0 0 0.5]);
end

% Status banner
statusColors = struct('PROCEED',[0 0.8 0],'SLOW',[1 0.6 0],'STOP',[1 0 0]);
banner = sprintf('ROBOT: %s  |  Humans: %d', robotStatus, humanCount);
text(imgW*0.02, imgH*0.05, banner, 'Color', statusColors.(robotStatus),...
     'FontSize',13, 'FontWeight','bold', 'BackgroundColor',[0 0 0 0.6]);

title('Annotated Frame – Robot Safety Zones');
legend([plot(nan,nan,'r-'),plot(nan,nan,'-','Color',[1 0.65 0]),plot(nan,nan,'g-')],...
       'HIGH Risk','MEDIUM Risk','LOW Risk','Location','southoutside');
hold off;

%% --- System Flow Diagram ---
subplot(1,2,2); axis off;
flowSteps = {
    '1. CAPTURE IMAGE (Camera/Webcam)';
    '↓';
    '2. RGB → HSV CONVERSION';
    '↓';
    '3. SKIN COLOR THRESHOLDING (HSV)';
    '↓';
    '4. MORPHOLOGICAL REFINEMENT';
    '↓';
    '5. CONNECTED COMPONENT ANALYSIS';
    '↓';
    '6. REGIONPROPS: Area, BBox, Centroid';
    '↓';
    '7. FILTER BY SIZE & ASPECT RATIO';
    '↓';
    '8. PIXEL → WORLD COORDINATE MAP';
    '↓';
    '9. RISK LEVEL CLASSIFICATION';
    '↓';
    sprintf('10. ROBOT ACTION: %s', robotStatus)
};

yPos = 0.98;
for k = 1:numel(flowSteps)
    clr = 'k';
    fsize = 9;
    fw = 'normal';
    if k == 1,  clr = [0 0.4 0.8]; fw = 'bold'; fsize = 10; end
    if k == numel(flowSteps), clr = statusColors.(robotStatus); fw = 'bold'; fsize = 11; end
    text(0.1, yPos, flowSteps{k}, 'FontSize', fsize, 'Color', clr,...
         'FontWeight', fw, 'Units','normalized');
    yPos = yPos - 0.056;
end
title('System Flow Diagram');

sgtitle('Task 11 – Vision-Based Robotic Perception Pipeline',...
        'FontSize',12,'FontWeight','bold');

if ~exist(outputDir,'dir'), mkdir(outputDir); end
saveas(gcf, fullfile(outputDir,'Task11_RoboticPerception.png'));
fprintf('\n[Saved] outputs/Task11_RoboticPerception.png\n');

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
