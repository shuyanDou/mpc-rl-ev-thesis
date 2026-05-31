function [Fx, Fy] = tireForcesPacejka(V, alpha, kappa, mu, Fz)
    assert(numel(kappa) == V.numWheels);
    assert(numel(mu) == V.numWheels);
    assert(numel(Fz) == V.numWheels);

    Cxfr = [1.69; 1.69];            % [front, rear]
    Bxfr = [11.7; 11.1];            % [front, rear]
    Exfr = [0.377; 0.362];          % [front, rear]
    Byfr = [8.86; 9.3];             % [front, rear]
    Cyfr = [1.19; 1.19];            % [front, rear]
    Eyfr = [-1.21; -1.11];          % [front, rear]
    Bx1fr = [12.4; 12.4];           % [front, rear]
    Bx2fr = [-10.8; -10.8];         % [front, rear]
    Cxafr = [1.09; 1.09];           % [front, rear]
    By1fr = [6.46; 6.46];           % [front, rear]
    By2fr = [4.2; 4.2];             % [front, rear]
    Cykfr = [1.08; 1.08];           % [front, rear]

    if V.numWheels == 4
        ix = [1;1;2;2];
    elseif V.numWheels == 2
        ix = [1;2];
    else
        error('All input arguments must have 2 or 4 elements!');
    end
    Cx = Cxfr(ix);
    Bx = Bxfr(ix);
    Ex = Exfr(ix);
    Cy = Cyfr(ix);
    By = Byfr(ix);
    Ey = Eyfr(ix);

    Bx1 = Bx1fr(ix);
    Bx2 = Bx2fr(ix);
    Cx_alpha = Cxafr(ix);
    By1 = By1fr(ix);
    By2 = By2fr(ix);
    Cy_kappa = Cykfr(ix);
    
    mux = mu;
    muy = mu;

    Fx0 = mux.*Fz.*sin(Cx.*atan(Bx.*kappa - Ex.*(Bx.*kappa - atan(Bx.*kappa))));
    Fy0 = muy.*Fz.*sin(Cy.*atan(By.*alpha - Ey.*(By.*alpha - atan(By.*alpha))));

    Hx_alpha = Bx1.*cos(atan(Bx2.*kappa));
    Gx_alpha = cos(Cx_alpha.*atan(Hx_alpha.*alpha));
    Fx = Fx0.*Gx_alpha;

    Hy_kappa = By1.*cos(atan(By2.*alpha));
    Gy_kappa = cos(Cy_kappa.*atan(Hy_kappa.*kappa));
    Fy = Fy0.*Gy_kappa;
end