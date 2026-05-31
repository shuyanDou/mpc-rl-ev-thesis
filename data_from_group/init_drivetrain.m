% el_power_mdl = 1;
el_power_mdl = 2;

switch simOpts.drvtrainConfig 
    case 'motorOnEachWheel'
        assert(V.numWheels == 2 || V.numWheels == 4, 'Either 2 or 4 wheels are needed!');
        if V.numWheels == 2
            motID = {'front', 'rear'};
        else
            motID = {'front left', 'front right', 'rear left', 'rear right'};
        end        
        
        for j = 1:V.numWheels
            V.EM(j).ID = motID(j);
            V.EM(j).pwrMax = 67e3;          %[W] max power 
            V.EM(j).trqMax = 125;           %[Nm] max torque 
            V.EM(j).spdMax = 15e3*pi/30;    %[rad/s] max speed 
            V.EM(j).gearRatio = 10;         %[-] gearing ratio
            if el_power_mdl == 1
                c = [785.4495862136  0.0005576977  0.0502966580  0.0000002610];
                V.EM(j).elPwr = @(w, M) c(1) + c(2)*w.^2 + c(3)*M.^2 + c(4)*(w.*M).^2 + w.*M;
            else
                c = [1.8400940501  8.2984665644  -0.0003814964  0.0214744402  0.0000001078];
                V.EM(j).elPwr = @(w, M) c(1)*sqrt(w.^2+1e2) + c(2).*sqrt(M.^2+1e1) + c(3)*w.^2 + c(4)*M.^2 + c(5)*(w.*M).^2 + w.*M;
            end
        end
        umin = [-V.maxSteerAngle; -[V.EM.trqMax]'];
        umax = [ V.maxSteerAngle;  [V.EM.trqMax]'];  
        nu = numel(umin);
        assert(numel(umax) == nu);

        u = casadi.SX.sym('u', nu);                 % control inputs       
        
        if any(idx_wheels == 0)
            w_EM = v_V/V.wheelRadius.*[V.EM.gearRatio]';
        else 
            w_EM = x(idx_wheels).*[V.EM.gearRatio]';
        end

        M_W = u(2:V.numWheels+1).*[V.EM.gearRatio]';

    case 'openDiffFront'
        assert(V.numWheels == 4, 'Only 4-wheel models work with this drivetrain!');
        motID = {'front left', 'front right', 'rear left', 'rear right'};
        j = 1;
        V.EM(j).ID = motID(j);
        V.EM(j).pwrMax = 213e3;         %[W] max power 
        V.EM(j).trqMax = 400;           %[Nm] max torque 
        V.EM(j).spdMax = 15e3*pi/30;    %[rad/s] max speed 
        V.EM(j).gearRatio = 10;         %[-] gearing ratio
        if el_power_mdl == 1
            c = [2513.4385292404  0.0017846326  0.0157177061  0.0000000816];
            V.EM(j).elPwr = @(w, M) c(1) + c(2)*w.^2 + c(3)*M.^2 + c(4)*(w.*M).^2 + w.*M;
        else
            c = [5.9404059829  8.1245836938  -0.0012461358  0.0071745803  0.0000000334];
            V.EM(j).elPwr = @(w, M) c(1)*sqrt(w.^2+1e2) + c(2).*sqrt(M.^2+1e1) + c(3)*w.^2 + c(4)*M.^2 + c(5)*(w.*M).^2 + w.*M;
        end
        
        umin = [-V.maxSteerAngle; -[V.EM.trqMax]'];
        umax = [ V.maxSteerAngle;  [V.EM.trqMax]'];  
        nu = numel(umin);
        assert(numel(umax) == nu);

        u = casadi.SX.sym('u', nu);                     % control inputs       
        w_EM = casadi.SX.sym('w_EM', numel(V.EM), 1);   % speed of motors
        M_W = casadi.SX.sym('M_W', V.numWheels, 1);     % wheel torques

        % front axle
        [M_W(1:2), w_EM(1)] = openDiffAxle(V.EM(1).gearRatio, u(2), x(idx_wheels(1:2))); 
        % rear axle
        M_W(3:4) = 0;

    case 'openDiffFrontOpenDiffRear'
        assert(V.numWheels == 4, 'Only 4-wheel models work with this drivetrain!');
        assert(V.numStates > 6, 'States for wheels speed are required!');
        motID = {'front', 'rear'};
        for j = 1:2
            V.EM(j).ID = motID(j);
            V.EM(j).pwrMax = 133e3;         %[W] max power 
            V.EM(j).trqMax = 250;           %[Nm] max torque 
            V.EM(j).spdMax = 15e3*pi/30;    %[rad/s] max speed 
            V.EM(j).gearRatio = 10;         %[-] gearing ratio
            if el_power_mdl == 1
                c = [1570.8991048599  0.0011153954  0.0251483295  0.0000001305];
                V.EM(j).elPwr = @(w, M) c(1) + c(2)*w.^2 + c(3)*M.^2 + c(4)*(w.*M).^2 + w.*M;
            elseif el_power_mdl == 2
                c = [3.7054622193  8.1666732372  -0.0007752409  0.0112997765  0.0000000535];
                V.EM(j).elPwr = @(w, M) c(1)*sqrt(w.^2+1e2) + c(2).*sqrt(M.^2+1e1) + c(3)*w.^2 + c(4)*M.^2 + c(5)*(w.*M).^2 + w.*M;
            end
        end
        umin = [-V.maxSteerAngle; -[V.EM.trqMax]'];
        umax = [ V.maxSteerAngle;  [V.EM.trqMax]'];  
        nu = numel(umin);
        assert(numel(umax) == nu);

        u = casadi.SX.sym('u', nu);                     % control inputs       
        w_EM = casadi.SX.sym('w_EM', numel(V.EM), 1);   % speed of motors
        M_W = casadi.SX.sym('M_W', V.numWheels, 1);     % wheel torques

        % front axle
        [M_W(1:2), w_EM(1)] = openDiffAxle(V.EM(1).gearRatio, u(2), x(idx_wheels(1:2))); 
        % rear axle
        [M_W(3:4), w_EM(2)] = openDiffAxle(V.EM(2).gearRatio, u(3), x(idx_wheels(3:4))); 

    case 'openDiffFrontETVRear'
        assert(V.numWheels == 4, 'Only 4-wheel models work with this drivetrain!');
        assert(V.numStates > 6, 'States for wheels speed are required!');
        motID = {'front', 'rear', 'ETV'};
        for j = 1:2
            V.EM(j).ID = motID(j);
            V.EM(j).pwrMax = 133e3;         %[W] max power 
            V.EM(j).trqMax = 250;           %[Nm] max torque 
            V.EM(j).spdMax = 15e3*pi/30;    %[rad/s] max speed 
            V.EM(j).gearRatio = 10;         %[-] gearing ratio
            if el_power_mdl == 1
                c = [1570.8991048599  0.0011153954  0.0251483295  0.0000001305];
                V.EM(j).elPwr = @(w, M) c(1) + c(2)*w.^2 + c(3)*M.^2 + c(4)*(w.*M).^2 + w.*M;
            elseif el_power_mdl == 2
                c = [3.7054622193  8.1666732372  -0.0007752409  0.0112997765  0.0000000535];
                V.EM(j).elPwr = @(w, M) c(1)*sqrt(w.^2+1e2) + c(2).*sqrt(M.^2+1e1) + c(3)*w.^2 + c(4)*M.^2 + c(5)*(w.*M).^2 + w.*M;
            end
        end
        j = 3;                              % ETV
        V.EM(j).ID = motID(j);
        V.EM(j).pwrMax = 8e3;               %[W] max power 
        V.EM(j).trqMax = 40;                %[Nm] max torque 
        V.EM(j).spdMax = 37.5e3*pi/30;      %[rad/s] max speed 
        V.EM(j).gearRatio = 50;             %[-] gearing ratio
        V.EM(j).elPwr = @(w, M) ((1/0.98 + 0.98)*w.*M + sqrt((1/0.98 - 0.98)^2*(w.*M).^2 + 5e2))/2;

        umin = [-V.maxSteerAngle; -[V.EM.trqMax]'];
        umax = [ V.maxSteerAngle;  [V.EM.trqMax]'];  
        nu = numel(umin);
        assert(numel(umax) == nu);

        u = casadi.SX.sym('u', nu);                     % control inputs       
        w_EM = casadi.SX.sym('w_EM', numel(V.EM), 1);   % speed of motors
        M_W = casadi.SX.sym('M_W', V.numWheels, 1);     % wheel torques

        % front axle
        [M_W(1:2), w_EM(1)] = openDiffAxle(V.EM(1).gearRatio, u(2), x(idx_wheels(1:2))); 
        % rear axle
        [M_W(3:4), w_EM(2:3)] = etvDiffAxle(V.EM(2).gearRatio, V.EM(3).gearRatio, u(3), u(4), x(idx_wheels(3:4)));

    case 'openDiffFrontTVDCRear'              
        assert(V.numWheels == 4, 'Only 4-wheel models work with this drivetrain!');
        assert(V.numStates > 6, 'States for wheels speed are required!');
        motID = {'front', 'rear'};
        for j = 1:2
            V.EM(j).ID = motID(j);
            V.EM(j).pwrMax = 133e3;         %[W] max power 
            V.EM(j).trqMax = 250;           %[Nm] max torque 
            V.EM(j).spdMax = 15e3*pi/30;    %[rad/s] max speed 
            V.EM(j).gearRatio = 10;         %[-] gearing ratio
            if el_power_mdl == 1
                c = [1570.8991048599  0.0011153954  0.0251483295  0.0000001305];
                V.EM(j).elPwr = @(w, M) c(1) + c(2)*w.^2 + c(3)*M.^2 + c(4)*(w.*M).^2 + w.*M;
            elseif el_power_mdl == 2
                c = [3.7054622193  8.1666732372  -0.0007752409  0.0112997765  0.0000000535];
                V.EM(j).elPwr = @(w, M) c(1)*sqrt(w.^2+1e2) + c(2).*sqrt(M.^2+1e1) + c(3)*w.^2 + c(4)*M.^2 + c(5)*(w.*M).^2 + w.*M;
            end
        end
                %steering angle;  el. motors torque; left/right torque ratio; rear el. motor speed
        umin = [-V.maxSteerAngle; -[V.EM.trqMax]'; 0; 0];
        umax = [ V.maxSteerAngle;  [V.EM.trqMax]'; 1; V.EM(2).spdMax];  
        nu = numel(umin);
        assert(numel(umax) == nu);

        u = casadi.SX.sym('u', nu);                     % control inputs       
        w_EM = casadi.SX.sym('w_EM', numel(V.EM), 1);   % speed of motors
        M_W = casadi.SX.sym('M_W', V.numWheels, 1);     % wheel torques

        % front axle
        [M_W(1:2), w_EM(1)] = openDiffAxle(V.EM(1).gearRatio, u(2), x(idx_wheels(1:2))); 
        % rear axle
        M_W(3:4) = tvdcDiffAxle(V.EM(2).gearRatio, u(3), u(4));
        w_EM(2) = u(5);
end

%% functions for computing wheels torques and EMs speeds
function [M_W, w_EM] = openDiffAxle(diffGear, M_EM, w) 
    M_W = diffGear*0.5*[M_EM; M_EM];
    w_EM = diffGear*0.5*sum(w);
end

function [M_W, w_EM] = etvDiffAxle(diffGear, etvGear, M_EM, M_ETV, w)
    M_W = 0.5*[diffGear*M_EM - etvGear*M_ETV; ...
               diffGear*M_EM + etvGear*M_ETV]; 

    w_EM = 0.5*[diffGear*(w(2) + w(1)); ... % drive motor speed
                 etvGear*(w(2) - w(1))];    % ETV motor speed
end

function M_W = tvdcDiffAxle(diffGear, M_EM, r)
    M_W = diffGear*M_EM*[r; 1 - r];
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%   Created by Nikolce Murgovski, 2022-08.