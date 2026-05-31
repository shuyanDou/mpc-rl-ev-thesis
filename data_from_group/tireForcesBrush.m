function [Fx, Fy] = tireForcesBrush(V, alpha, kappa, mu, Fz)
    assert(numel(kappa) == V.numWheels);
    assert(numel(mu) == V.numWheels);
    assert(numel(Fz) == V.numWheels);

%     Ca = [50000; 50000];        %[N/rad], [front, rear] cornering stifness for one tire on the front axle
%     Ck = [38000; 38000];        %[N] [front, rear], longitudinal tire stiffness for one tire on the front axle
    
    % Parameters calibrated from Pacejka's model, assuming no combined slip
    Ca = [86845; 79003];  %[N/rad], [front, rear] cornering stifness for one tire on the front axle
    Ck = [114680; 94294]; %[N]

    if V.numWheels == 4
        ix = [1;1;2;2];
    elseif V.numWheels == 2
        ix = [1;2];
    else
        error('All input arguments must have 2 or 4 elements!');
    end
    C_x = Ck(ix);
    C_y = Ca(ix);

    f_f = sqrt((C_x.*kappa./(1+kappa)).^2 + (C_y.*tan(alpha)./(1+kappa)).^2 + 1);
    F_f = f_f - f_f.^2./(3*mu.*Fz) + f_f.^3./(27*mu.^2.*Fz.^2);
    F_f_sat = min(F_f, mu.*Fz);
    Fx = C_x.*kappa./(1+kappa)./(f_f + 1).*F_f_sat;
    Fy = C_y.*tan(alpha)./(1+kappa)./(f_f + 1).*F_f_sat;
end