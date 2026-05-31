function [Fx, Fy] = tireForcesLinear(V, alpha, kappa, mu, Fz)
    assert(numel(kappa) == V.numWheels);

%     Ca = [50000; 50000];        %[N/rad], [front, rear] cornering stifness for one tire on the front axle
%     Ck = [38000; 38000];        %[N] [front, rear], longitudinal tire stiffness for one tire on the front axle
    
    % Parameters calibrated from Pacejka's model, assuming no combined slip
    Ca = [86845; 79003];  %[N/rad], [front, rear] cornering stifness for one tire on the front axle
    Ck = [114680; 94294]; %[N] [front, rear], longitudinal tire stiffness for one tire on the front axle

    if V.numWheels == 4
        ix = [1;1;2;2];
    elseif V.numWheels == 2
        ix = [1;2];
    else
        error('All input arguments must have 2 or 4 elements!');
    end
    C_x = Ck(ix);
    C_y = Ca(ix);
    Fx = 4/V.numWheels*C_x.*kappa;
    Fy = 4/V.numWheels*C_y.*tan(alpha);
end