classdef DefaultVehicle < matlab.mixin.Copyable 
% Generic vehicle implemented as a copyable handle class. 
% State vector:  
%   x(1) = x_I:         [m] longitudinal position of CoG in inertial frame
%   x(2) = y_I:         [m] lateral position of CoG in inertial frame
%   x(3) = dot_x_V:     [m/s] longitudinal velocity of CoG in vehicle frame
%   x(4) = dot_y_V:     [m/s] = lateral velocity of CoG in vehicle frame
%   x(5) = psi:         [rad] yaw angle (heading)
%   x(6) = dot_psi:     [rad/s] yaw rate
%   x(7) = delta:       [rad] steering angle
%   x(8) = omega_fl:    [rad/s] angular speed of front left wheel
%   x(9) = omega_fr:    [rad/s] angular speed of front right wheel
%   x(10) = omega_rl:   [rad/s] angular speed of rear left wheel
%   x(11) = omega_rr:   [rad/s] angular speed of rear right wheel
%   x(12) = M_fl:       [Nm] torque of front left wheel
%   x(13) = M_fr:       [Nm] torque of front right wheel
%   x(14) = M_rl:       [Nm] torque of rear left wheel
%   x(15) = M_rr:       [Nm] torque of rear right wheel
%   x(16) = alpha_fl:   [-] slip angle of front left wheel
%   x(17) = alpha_fr:   [-] slip angle of front right wheel
%   x(18) = alpha_rl:   [-] slip angle of rear left wheel
%   x(19) = alpha_rr:   [-] slip angle of rear right wheel
%   x(20) = phi:        [rad] roll angle 
%   x(21) = dot_phi:    [rad/s] roll rate
%   x(22) = theta:      [rad] pitch angle 
%   x(23) = dot_theta:  [rad/s] pitch rate

properties
    % powertrain
    EM = struct;                    % array structure of all electric machines
       
    % chassis
    numWheels = 4;                  %[-] number of wheels
    lenCoG2frontAxle = 1.357;       %[m] length from CoG to front axle
    lenCoG2rearAxle = 1.380;        %[m] length from CoG to rear axle
    trackWidth = 1.609;             %[m] track width
    heightCoG = 0.5;                %[m] height of CoG from the ground
    heightRollCenter = 0.25;        %[m] height of roll center from the ground
    mass = 2287.2;                  %[kg] total mass
    lenRelax = 0.3;                 %[m] relaxation length
    Ixx = 774.506;                  %[kgm2] chassis rotational inertia around x axis
    Iyy = 3128.126;                 %[kgm2] chassis rotational inertia around y axis
    Izz = 3499.319;                 %[kgm2] chassis rotational inertia around z axis
    KspringDampRoll = 89000;        %[Nm/rad] spring coefficient in roll direction
    DspringDampRoll = 8000;         %[Nms/rad] damping coefficient in roll direction
    KspringDampPitch = 363540;      %[Nm/rad] spring coefficient in pitch direction
    DspringDampPitch = 30960;       %[Nms/rad] damping coefficient in pitch direction
    lenRearAxle2Rear = 1.00;        %[m] length from rear bumber to rear axle
    lenFrontAxle2Front = 0.858;     %[m] length from front axle to front bumber
    width = 2.097;                  %[m] vehicle width
    frontArea = 2.58;               %[m2] frontal area
    dragCoeff = 0.304;              %[-] air drag coefficient 

    % wheels
    wheelRadius = 0.340;           %[m] wheel radius
    wheelWidth = 0.225;             %[m] tire width 
    Iw = 4;                         %[kgm2] wheel rotational inertia
       
    % function pointers 
    tireForces = @tireForcesLinear; % pointer to function that computes tire forces
    verticalForces = @verticalForcesSS; % pointer to function that computes vertical forces at each tire
    rollResistForce = @tireRollResistBasic; % pointer to function that computes vertical forces at each tire
    
    % limits
    maxSteerAngle = 40*pi/180;      %[rad] maximum steering angle
    maxSteerRate = 1;               %[rad/s] maximum steering rate
    
    % plotting purposes
    color = 'b';                    % chassis color
    facealpha = 0.75;               % face alpha (transparency)
    plotSurroundingRectangle = false;
    plotReferencePoint = true;
    x;                              % state vector
    numStates = 10;                 % number of states
end

properties (SetAccess = private)
   length = NaN;                   %[m] vehicle length
   frontwheelspos = NaN(2,2);      %[m] front wheels position
   hgtfrontwheels = [];            %[hgtransform] hgtransform objects for the front wheels.    
   hgt = [];                       %[hgtransform] hgtransform object of the vehicle.
end

methods
     % constructor
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    function obj = DefaultVehicle()  
        obj.x = zeros(obj.numStates, 1);
        obj.length = obj.lenCoG2frontAxle + obj.lenCoG2rearAxle + obj.lenRearAxle2Rear + obj.lenFrontAxle2Front; 
    end

     % Vehicle dynamics
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    [dot_x, y] = dynamics(V, x, u, ~, opts)

    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    function plot(obj)
    % Plots the vehicle chassis.
        if isempty(obj.hgt) || ~ishghandle(obj.hgt,'hgtransform')
            obj.hgt=hgtransform;
            obj.hgtfrontwheels=[hgtransform('Parent',obj.hgt); ...
                                hgtransform('Parent',obj.hgt)];
                        
            w=740;                  % original width of the scaled vehicle in the image
            len=1643;               % original length of the scaled vehicle in the image
            sx=obj.length/len;      % longitudinal scaling
            sy=obj.width/w;         % lateral scaling
            ww = obj.wheelWidth/sy; % wheel width
            R = obj.wheelRadius/sx; % wheel radius
            frontaxlepos = obj.lenCoG2frontAxle + obj.lenCoG2rearAxle + obj.lenRearAxle2Rear;
          
            % plot front wheels
            xx = frontaxlepos/sx - R;
            y = 53;
            rectangle('Position',[xx,y,2*R,ww],'Curvature',0.2,'FaceColor',0.2*[1 1 1],'Parent',obj.hgtfrontwheels(1));
            rectangle('Position',[xx,w-y-ww,2*R,ww],'Curvature',0.2,'FaceColor',0.2*[1 1 1],'Parent',obj.hgtfrontwheels(2));
            wheelpos = [xx+R, 53+ww/2; xx+R, w-(53+ww/2)];
            
            
            % plot rear wheels
            xx=obj.lenRearAxle2Rear/sx - R;    
            rectangle('Position',[xx,y,2*R,ww],'Curvature',0.2,'FaceColor',0.2*[1 1 1],'Parent',obj.hgt);
            rectangle('Position',[xx,w-y-ww,2*R,ww],'Curvature',0.2,'FaceColor',0.2*[1 1 1],'Parent',obj.hgt);
            
            % plot outer contour of chassis
            xx=[5,   7,   19,  38,  56,  101, 214, 1024, 1005, 1013, 1031, 1046, 1081, 1309, 1449, 1528, 1579, 1608, 1630, 1640, 1643];
            y=[w/2, 253, 188, 142, 118, 88,  50,  49,   10,   4,   5,     13,   50,   46,   50,   86,   138,  175,  216,  272,  w/2];
            fill([xx,fliplr(xx(1:end-1))], ...
                [y, w-fliplr(y(1:end-1))], ...
                obj.color,'EdgeColor','none','Parent',obj.hgt,'FaceAlpha',obj.facealpha);
            
            % rear window
            xx=[161, 167, 179, 316, 464, 448, 439, 436];
            y=[w/2, 251, 156, 155, 167, 207, 274, w/2];
            fill([xx,fliplr(xx(1:end-1))], ...
                [y, w-fliplr(y(1:end-1))], ...
                'k','EdgeColor','none','Parent',obj.hgt,'FaceAlpha',obj.facealpha);

            % front window
            xx=[940, 937, 928, 906, 1135, 1166, 1191, 1210, 1237, 1256, 1264, 1266];
            y=[w/2, 282, 227, 161, 100,  100,  109,  125,  171,  258,  312,  w/2];
            fill([xx,fliplr(xx(1:end-1))], ...
                [y, w-fliplr(y(1:end-1))], ...
                'k','EdgeColor','none','Parent',obj.hgt,'FaceAlpha',obj.facealpha);

            % side windows
            xx=[383, 495, 738, 1128, 1105, 898, 768, 567, 455, 382, 383];
            y=[105, 90,  79,  75,   93,   136, 150, 152, 137, 120, 105];
            fill(xx,y,'k','EdgeColor','none','FaceAlpha',obj.facealpha,'Parent',obj.hgt);
            fill(xx,w-y,'k','EdgeColor','none','FaceAlpha',obj.facealpha,'Parent',obj.hgt);

            % head lights
            xx=[1429, 1437, 1453, 1483, 1510, 1534, 1560, 1582, 1437, 1429];
            y=[87,   78,   72,   73,   83,  103,   129,  166,  99,   87];
            fill(xx,y,'k','EdgeColor','none','FaceAlpha',obj.facealpha,'Parent',obj.hgt);
            fill(xx,w-y,'k','EdgeColor','none','FaceAlpha',obj.facealpha,'Parent',obj.hgt);

            % rear lights
            xx=[45,  55,  73,  101, 214, 113, 96,  73,  45];
            y=[235, 169, 107, 88,  50, 100, 115, 158, 235];
            fill(xx,y,'k','EdgeColor','none','FaceAlpha',obj.facealpha,'Parent',obj.hgt);
            fill(xx,w-y,'k','EdgeColor','none','FaceAlpha',obj.facealpha,'Parent',obj.hgt);
            

            obj.scale(obj.hgt,0,0,sx,sy);
            obj.frontwheelspos(:,1) = wheelpos(:,1)*sx - obj.lenRearAxle2Rear - obj.lenCoG2rearAxle;
            obj.frontwheelspos(:,2) = wheelpos(:,2)*sy - obj.width/2;
            
            if obj.plotSurroundingRectangle
                xrear = -obj.lenRearAxle2Rear - obj.lenCoG2rearAxle;
                xfront = xrear + obj.length;
                plot([xrear, xfront, xfront, xrear, xrear], obj.width/2*[1, 1, -1, -1, 1], ...
                    'Color', obj.color, 'Parent', obj.hgt);
            end
            
            % plot CoG as a plus sign
            if obj.plotReferencePoint
                plot([-0.1 0.1]*obj.width,[0 0],'w','LineWidth',1.5,'Parent',obj.hgt);
                plot([0 0],[-0.1 0.1]*obj.width,'w','LineWidth',1.5,'Parent',obj.hgt);
            end
        end
        
        %% turn the front wheels
        for j=1:numel(obj.hgtfrontwheels)
            frontwheelangle = obj.x(7);
            obj.hgtfrontwheels(j).Matrix=makehgtform('translate',obj.frontwheelspos(j,1),obj.frontwheelspos(j,2),0) ... 
                * makehgtform('zrotate',frontwheelangle) ...
                * makehgtform('translate',-obj.frontwheelspos(j,1),-obj.frontwheelspos(j,2),0);
        end

        % translate/rotate the vehicle
        obj.hgt.Matrix=makehgtform('translate',obj.x(1),obj.x(2),0)*makehgtform('zrotate',obj.x(5));
    end
   
end

methods (Hidden, Access=protected)
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    function scale(obj,hgt,minx,miny,sx,sy)
        % scale all shapes and center around the CoG
        for j=1:numel(hgt.Children)
            if ishghandle(hgt.Children(j),'hgtransform')
                obj.scale(hgt.Children(j),minx,miny,sx,sy)
            else
                if isequal(class(hgt.Children(j)),'matlab.graphics.primitive.Rectangle')
                    hgt.Children(j).Position = (hgt.Children(j).Position - [minx,miny,minx,miny]).*[sx,sy,sx,sy] ...
                        - [obj.lenRearAxle2Rear + obj.lenCoG2rearAxle,obj.width/2,0,0];
                else
                    hgt.Children(j).Vertices(:,1)=(hgt.Children(j).Vertices(:,1)-minx)*sx - obj.lenRearAxle2Rear - obj.lenCoG2rearAxle;
                    hgt.Children(j).Vertices(:,2)=(hgt.Children(j).Vertices(:,2)-miny)*sy - obj.width/2;
                end
            end
        end
    end
end

end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%   Created by Nikolce Murgovski, 2021-12.