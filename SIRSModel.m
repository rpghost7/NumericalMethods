clc;
clear;
close all;

% Parameters
beta = 0.5;
gamma = 0.2;
nu = 0.1;
b = 0.01;
   
N = 1000;

% Initial conditions
S0 = 990; I0 = 10; R0 = 0;

% Time
t0 = 0; t_end = 100;
h = 4;
t = t0:h:t_end;
n = length(t);

%% ================= RK4 =================
S_rk = zeros(1,n);
I_rk = zeros(1,n);
R_rk = zeros(1,n);

S_rk(1)=S0; I_rk(1)=I0; R_rk(1)=R0;

fS = @(S,I,R) (-beta/N)*S*I + b*N - b*S + nu*R;
fI = @(S,I,R) (beta/N)*S*I - (gamma + b)*I;
fR = @(S,I,R) gamma*I - (b + nu)*R;

for k = 1:n-1
    
    % RK4 steps
    k1_S = fS(S_rk(k), I_rk(k), R_rk(k));
    k1_I = fI(S_rk(k), I_rk(k), R_rk(k));
    k1_R = fR(S_rk(k), I_rk(k), R_rk(k));
    
    k2_S = fS(S_rk(k)+0.5*h*k1_S, I_rk(k)+0.5*h*k1_I, R_rk(k)+0.5*h*k1_R);
    k2_I = fI(S_rk(k)+0.5*h*k1_S, I_rk(k)+0.5*h*k1_I, R_rk(k)+0.5*h*k1_R);
    k2_R = fR(S_rk(k)+0.5*h*k1_S, I_rk(k)+0.5*h*k1_I, R_rk(k)+0.5*h*k1_R);
    
    k3_S = fS(S_rk(k)+0.5*h*k2_S, I_rk(k)+0.5*h*k2_I, R_rk(k)+0.5*h*k2_R);
    k3_I = fI(S_rk(k)+0.5*h*k2_S, I_rk(k)+0.5*h*k2_I, R_rk(k)+0.5*h*k2_R);
    k3_R = fR(S_rk(k)+0.5*h*k2_S, I_rk(k)+0.5*h*k2_I, R_rk(k)+0.5*h*k2_R);
    
    k4_S = fS(S_rk(k)+h*k3_S, I_rk(k)+h*k3_I, R_rk(k)+h*k3_R);
    k4_I = fI(S_rk(k)+h*k3_S, I_rk(k)+h*k3_I, R_rk(k)+h*k3_R);
    k4_R = fR(S_rk(k)+h*k3_S, I_rk(k)+h*k3_I, R_rk(k)+h*k3_R);
    
    S_rk(k+1) = S_rk(k) + (h/6)*(k1_S + 2*k2_S + 2*k3_S + k4_S);
    I_rk(k+1) = I_rk(k) + (h/6)*(k1_I + 2*k2_I + 2*k3_I + k4_I);
    R_rk(k+1) = R_rk(k) + (h/6)*(k1_R + 2*k2_R + 2*k3_R + k4_R);

    % Print every 10 steps
    if mod(k,10) == 0
        fprintf('[RK4] Step %d | t=%.2f | S=%.4f | I=%.4f | R=%.4f\n', ...
            k, t(k+1), S_rk(k+1), I_rk(k+1), R_rk(k+1));
    end
end
%% ================= TRAPEZOIDAL (NEWTON) =================

S_tr = zeros(1,n);
I_tr = zeros(1,n);
R_tr = zeros(1,n);

S_tr(1)=S0; I_tr(1)=I0; R_tr(1)=R0;

tol = 1e-6;
max_iter = 20;

for k = 1:n-1
    
    % Initial guess
    S_new = S_tr(k);
    I_new = I_tr(k);
    R_new = R_tr(k);
    
    fS_n = fS(S_tr(k), I_tr(k), R_tr(k));
    fI_n = fI(S_tr(k), I_tr(k), R_tr(k));
    fR_n = fR(S_tr(k), I_tr(k), R_tr(k));
    
    for iter = 1:max_iter
        
        % ---------- F vector ----------
        F1 = S_new - S_tr(k) - (h/2)*(fS_n + fS(S_new,I_new,R_new));
        F2 = I_new - I_tr(k) - (h/2)*(fI_n + fI(S_new,I_new,R_new));
        F3 = R_new - R_tr(k) - (h/2)*(fR_n + fR(S_new,I_new,R_new));
        
        F = [F1; F2; F3];
        
        % ---------- Jacobian ----------
        % Partial derivatives
        dF1_dS = 1 - (h/2)*(-beta/N * I_new - b);
        dF1_dI = -(h/2)*(-beta/N * S_new);
        dF1_dR = -(h/2)*(nu);
        
        dF2_dS = -(h/2)*(beta/N * I_new);
        dF2_dI = 1 - (h/2)*(beta/N * S_new - (gamma + b));
        dF2_dR = 0;
        
        dF3_dS = 0;
        dF3_dI = -(h/2)*(gamma);
        dF3_dR = 1 - (h/2)*(-(b + nu));
        
        J = [dF1_dS dF1_dI dF1_dR;
             dF2_dS dF2_dI dF2_dR;
             dF3_dS dF3_dI dF3_dR];
        
        % ---------- Solve ----------
        delta = -J \ F;
        
        S_new = S_new + delta(1);
        I_new = I_new + delta(2);
        R_new = R_new + delta(3);
        
        % Convergence check
        if norm(delta,inf) < tol
            break;
        end
    end
    
    S_tr(k+1) = S_new;
    I_tr(k+1) = I_new;
    R_tr(k+1) = R_new;
    
    % Print
    if mod(k,10)==0
        fprintf('[TR-Newton] Step %d | t=%.2f | S=%.4f | I=%.4f | R=%.4f\n',...
            k, t(k+1), S_new, I_new, R_new);
    end
end


%% ================= AB4-AM4 =================
S_ab4 = zeros(1,n);
I_ab4 = zeros(1,n);
R_ab4 = zeros(1,n);

S_ab4(1)=S0; I_ab4(1)=I0; R_ab4(1)=R0;

% ---- RK4 STARTUP (first 3 steps) ----
for k = 1:3
    k1_S = fS(S_ab4(k), I_ab4(k), R_ab4(k));
    k1_I = fI(S_ab4(k), I_ab4(k), R_ab4(k));
    k1_R = fR(S_ab4(k), I_ab4(k), R_ab4(k));
    
    k2_S = fS(S_ab4(k)+0.5*h*k1_S, I_ab4(k)+0.5*h*k1_I, R_ab4(k)+0.5*h*k1_R);
    k2_I = fI(S_ab4(k)+0.5*h*k1_S, I_ab4(k)+0.5*h*k1_I, R_ab4(k)+0.5*h*k1_R);
    k2_R = fR(S_ab4(k)+0.5*h*k1_S, I_ab4(k)+0.5*h*k1_I, R_ab4(k)+0.5*h*k1_R);
    
    k3_S = fS(S_ab4(k)+0.5*h*k2_S, I_ab4(k)+0.5*h*k2_I, R_ab4(k)+0.5*h*k2_R);
    k3_I = fI(S_ab4(k)+0.5*h*k2_S, I_ab4(k)+0.5*h*k2_I, R_ab4(k)+0.5*h*k2_R);
    k3_R = fR(S_ab4(k)+0.5*h*k2_S, I_ab4(k)+0.5*h*k2_I, R_ab4(k)+0.5*h*k2_R);
    
    k4_S = fS(S_ab4(k)+h*k3_S, I_ab4(k)+h*k3_I, R_ab4(k)+h*k3_R);
    k4_I = fI(S_ab4(k)+h*k3_S, I_ab4(k)+h*k3_I, R_ab4(k)+h*k3_R);
    k4_R = fR(S_ab4(k)+h*k3_S, I_ab4(k)+h*k3_I, R_ab4(k)+h*k3_R);
    
    S_ab4(k+1) = S_ab4(k) + (h/6)*(k1_S + 2*k2_S + 2*k3_S + k4_S);
    I_ab4(k+1) = I_ab4(k) + (h/6)*(k1_I + 2*k2_I + 2*k3_I + k4_I);
    R_ab4(k+1) = R_ab4(k) + (h/6)*(k1_R + 2*k2_R + 2*k3_R + k4_R);
end

for k = 4:n-1
    
    % previous function values
    fS_n   = fS(S_ab4(k),   I_ab4(k),   R_ab4(k));
    fS_nm1 = fS(S_ab4(k-1), I_ab4(k-1), R_ab4(k-1));
    fS_nm2 = fS(S_ab4(k-2), I_ab4(k-2), R_ab4(k-2));
    fS_nm3 = fS(S_ab4(k-3), I_ab4(k-3), R_ab4(k-3));
    
    fI_n   = fI(S_ab4(k),   I_ab4(k),   R_ab4(k));
    fI_nm1 = fI(S_ab4(k-1), I_ab4(k-1), R_ab4(k-1));
    fI_nm2 = fI(S_ab4(k-2), I_ab4(k-2), R_ab4(k-2));
    fI_nm3 = fI(S_ab4(k-3), I_ab4(k-3), R_ab4(k-3));
    
    fR_n   = fR(S_ab4(k),   I_ab4(k),   R_ab4(k));
    fR_nm1 = fR(S_ab4(k-1), I_ab4(k-1), R_ab4(k-1));
    fR_nm2 = fR(S_ab4(k-2), I_ab4(k-2), R_ab4(k-2));
    fR_nm3 = fR(S_ab4(k-3), I_ab4(k-3), R_ab4(k-3));

    % Predictor (AB4)
    S_pred = S_ab4(k) + (h/24)*(55*fS_n - 59*fS_nm1 + 37*fS_nm2 - 9*fS_nm3);
    I_pred = I_ab4(k) + (h/24)*(55*fI_n - 59*fI_nm1 + 37*fI_nm2 - 9*fI_nm3);
    R_pred = R_ab4(k) + (h/24)*(55*fR_n - 59*fR_nm1 + 37*fR_nm2 - 9*fR_nm3);

    % Corrector (AM4)
    S_ab4(k+1) = S_ab4(k) + (h/24)*(9*fS(S_pred,I_pred,R_pred) + 19*fS_n - 5*fS_nm1 + fS_nm2);
    I_ab4(k+1) = I_ab4(k) + (h/24)*(9*fI(S_pred,I_pred,R_pred) + 19*fI_n - 5*fI_nm1 + fI_nm2);
    R_ab4(k+1) = R_ab4(k) + (h/24)*(9*fR(S_pred,I_pred,R_pred) + 19*fR_n - 5*fR_nm1 + fR_nm2);

    % Print
    if mod(k,10) == 0
        fprintf('[AB4] Step %d | t=%.2f | S=%.4f | I=%.4f | R=%.4f\n', ...
            k, t(k+1), S_ab4(k+1), I_ab4(k+1), R_ab4(k+1));
    end
end

%% ================= COMPARISON PLOTS =================



% ---- Susceptible ----
figure;
plot(t, S_rk, 'r', 'LineWidth', 2); hold on;
plot(t, S_tr, 'c--', 'LineWidth', 2);      
plot(t, S_ab4, 'g-.', 'LineWidth', 2);

legend('RK4','Trapezoidal','AB4-AM4');     
title('Susceptible Comparison');
xlabel('Time'); ylabel('Population');
grid on;


% ---- Infected ----
figure;
plot(t, I_rk, 'r', 'LineWidth', 2); hold on;
plot(t, I_tr, 'c--', 'LineWidth', 2);     
plot(t, I_ab4, 'g-.', 'LineWidth', 2);

legend('RK4','Trapezoidal','AB4-AM4');
title('Infected Comparison');
xlabel('Time'); ylabel('Population');
grid on;


% ---- Recovered ----
figure;
plot(t, R_rk, 'r', 'LineWidth', 2); hold on;
plot(t, R_tr, 'c--', 'LineWidth', 2);      % <-- was R_pc
plot(t, R_ab4, 'g-.', 'LineWidth', 2);

legend('RK4','Trapezoidal','AB4-AM4');
title('Recovered Comparison');
xlabel('Time'); ylabel('Population');
grid on;

%% ================= REFERENCE SOLUTION (ode15s) =================

tspan = [t0 t_end];
y0 = [S0; I0; R0];

% Define system
f = @(t,y) [
    (-beta/N)*y(1)*y(2) + b*N - b*y(1) + nu*y(3);
    (beta/N)*y(1)*y(2) - (gamma + b)*y(2);
    gamma*y(2) - (b + nu)*y(3)
];

% Solve using stiff solver
[t_ref, y_ref] = ode15s(f, tspan, y0);

% Extract components
S_ref = y_ref(:,1)';
I_ref = y_ref(:,2)';
R_ref = y_ref(:,3)';

% Interpolate to match your grid t
S_ref_interp = interp1(t_ref, S_ref, t, 'spline');
I_ref_interp = interp1(t_ref, I_ref, t, 'spline');
R_ref_interp = interp1(t_ref, R_ref, t, 'spline');

% --- Trapezoidal errors (replaces PC) ---
error_I_tr  = abs(I_ref_interp - I_tr);
error_S_tr  = abs(S_ref_interp - S_tr);
error_R_tr  = abs(R_ref_interp - R_tr);

% --- AB4 errors ---
error_I_ab4 = abs(I_ref_interp - I_ab4);
error_S_ab4 = abs(S_ref_interp - S_ab4);
error_R_ab4 = abs(R_ref_interp - R_ab4);

% --- RK4 coarse error ---
error_I_rk = abs(I_ref_interp - I_rk);
error_S_rk = abs(S_ref_interp - S_rk);
error_R_rk = abs(R_ref_interp - R_rk);


figure;

plot(t, error_I_rk, 'r', 'LineWidth', 2); hold on;
plot(t, error_I_tr, 'c--', 'LineWidth', 2);    
plot(t, error_I_ab4, 'g-.', 'LineWidth', 2);

legend('RK4 (h=4)','Trapezoidal','AB4-AM4');
xlabel('Time');
ylabel('Absolute Error');
title('Error Comparison (Reference: ode15s)');
grid on;

figure;

subplot(3,1,1);
plot(t, error_S_rk, 'r', t, error_S_tr, 'c--', t, error_S_ab4, 'g-.','LineWidth',2);
title('Error in Susceptible'); grid on;

subplot(3,1,2);
plot(t, error_I_rk, 'r', t, error_I_tr, 'c--', t, error_I_ab4, 'g-.','LineWidth',2);
title('Error in Infected'); grid on;

subplot(3,1,3);
plot(t, error_R_rk, 'r', t, error_R_tr, 'c--', t, error_R_ab4, 'g-.','LineWidth',2);
title('Error in Recovered'); grid on;

legend('RK4 (h=4)','Trapezoidal','AB4-AM4');