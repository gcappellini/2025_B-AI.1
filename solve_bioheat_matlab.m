%% Pennes Bio Heat Equation Solver using MATLAB PDE Toolbox
% Solves: du/dt = sigma * d²u/dx² - omega * u
% on domain x in [0, 1] with Dirichlet BC: u(0,t) = u(1,t) = 0
% Initial condition: u(x,0) = sin(pi*x)
%
% This script generates ground truth data to compare with the GNN solution

clear; clc; close all;

% Get script directory (folder where this .m file is located)
script_dir = fileparts(mfilename('fullpath'));
fprintf('Script directory: %s\n\n', script_dir);

%% Parameters (matching Python GNN script)
sigma = 0.05265;    % Thermal diffusivity
omega = 0.9;        % Perfusion coefficient
T_final = 1.0;     % Total simulation time [s]
N = 100;            % Number of spatial points

%% Spatial domain
x = linspace(0, 1, N)';  % Spatial coordinates [0, 1]

%% Initial condition
u0 = sin(pi * x);

%% Time span
% Create time vector matching the Python simulation
dt_python = 0.005;  % Time step used in Python
num_steps = floor(T_final / dt_python) + 1;
t_span = linspace(0, T_final, num_steps);

%% Define PDE coefficients
% PDE form: c * du/dt = x-derivative term + s*u
% For our equation: du/dt = sigma * d²u/dx² - omega * u
% We have: c = 1, m = 0 (parabolic), s = -omega
c = 1;      % Coefficient for time derivative
a = 0;      % Not used for this PDE type
f = sigma;  % Diffusion coefficient (multiplies d²u/dx²)
s = -omega; % Source term coefficient (multiplies u)

%% Solve PDE using pdepe
% pdepe requires functions for: pde definition, initial condition, boundary conditions

% PDE function: defines c, f, and s
pde_fun = @(x, t, u, dudx) deal(c, f, s * u);

% Initial condition function
ic_fun = @(x) sin(pi * x);

% Boundary conditions function
% p(xl,t) + q(xl,t)*f(xl,t)*du/dx = 0 at x = xl (left boundary)
% p(xr,t) + q(xr,t)*f(xr,t)*du/dx = 0 at x = xr (right boundary)
% For Dirichlet BC u = 0: set p = u, q = 0
bc_fun = @(xl, ul, xr, ur, t) deal(ul, 0, ur, 0);

%% Solve
fprintf('Solving Pennes bio heat equation using pdepe...\n');
fprintf('Parameters:\n');
fprintf('  N = %d spatial points\n', N);
fprintf('  sigma = %.5f (thermal diffusivity)\n', sigma);
fprintf('  omega = %.1f (perfusion coefficient)\n', omega);
fprintf('  T = %.1f s (total time)\n', T_final);
fprintf('  dt ≈ %.5f s (time step)\n', dt_python);
fprintf('  Number of time steps = %d\n', num_steps);
fprintf('\n');

tic;
% m = 0 for Cartesian coordinates (1D slab)
m = 0;
sol = pdepe(m, pde_fun, ic_fun, bc_fun, x, t_span);
elapsed_time = toc;

fprintf('Solution computed in %.4f seconds\n', elapsed_time);

% Extract solution (sol has shape: [length(t_span), length(x)])
u_matlab = sol;  % Temperature at all time steps and spatial points
t_matlab = t_span';

%% Save results for comparison with Python GNN

% Save results as CSV: columns x, t, u_matlab (one row per (x, t) pair)
output_csv = fullfile(script_dir, 'matlab_bioheat_data.csv');
[T_grid, X_grid] = meshgrid(t_matlab, x); % X_grid, T_grid: N x num_steps
U_grid = u_matlab'; % u_matlab: num_steps x N, so transpose to N x num_steps
% Reshape to column vectors for CSV
csv_data = [X_grid(:), T_grid(:), U_grid(:)];
dlmwrite(output_csv, csv_data);
fprintf('Saved results to %s\n\n', output_csv);

%% Visualization
fprintf('Creating visualization...\n');

% Figure 1: Temperature evolution
figure('Position', [100, 100, 1200, 800]);

% Plot 1: 3D surface plot
subplot(2, 2, 1);
surf(x, t_matlab, u_matlab, 'EdgeColor', 'none');
xlabel('Position x');
ylabel('Time t [s]');
zlabel('Temperature u(x,t)');
title('Temperature Evolution - 3D View');
colorbar;
view(45, 30);
shading interp;

% Plot 2: Contour plot
subplot(2, 2, 2);
contourf(x, t_matlab, u_matlab, 20);
xlabel('Position x');
ylabel('Time t [s]');
title('Temperature Evolution - Contour');
colorbar;

% Plot 3: Temperature profiles at different times
subplot(2, 2, 3);
time_indices = round(linspace(1, length(t_matlab), 5));
colors = lines(5);
hold on;
for i = 1:length(time_indices)
    idx = time_indices(i);
    plot(x, u_matlab(idx, :), 'LineWidth', 2, 'Color', colors(i,:), ...
         'DisplayName', sprintf('t = %.2f s', t_matlab(idx)));
end
hold off;
xlabel('Position x');
ylabel('Temperature u(x,t)');
title('Temperature Profiles at Different Times');
legend('Location', 'best');
grid on;

% Plot 4: Temperature decay at center point
subplot(2, 2, 4);
center_idx = round(N/2);
plot(t_matlab, u_matlab(:, center_idx), 'b-', 'LineWidth', 2);
xlabel('Time t [s]');
ylabel(sprintf('Temperature at x = %.2f', x(center_idx)));
title('Temperature Decay at Center Point');
grid on;

sgtitle('Pennes Bio Heat Equation - MATLAB Solution');

% Save figure
fig1_file = fullfile(script_dir, 'matlab_bioheat_solution.png');
saveas(gcf, fig1_file);
fprintf('Saved visualization to %s\n', fig1_file);

% %% Figure 2: Comparison at final time (if GNN data exists)
% bioheat_evo = fullfile(script_dir, 'bioheat_evolution.png');
% bioheat_comp = fullfile(script_dir, 'bioheat_comparison.png');

% if exist(bioheat_evo, 'file') || exist(bioheat_comp, 'file')
%     fprintf('\nNote: Run the Python GNN script to generate comparison plots.\n');
% else
%     % Create a reference plot for final time
%     figure('Position', [150, 150, 800, 600]);
%     plot(x, u_matlab(end, :), 'r-o', 'LineWidth', 2, 'MarkerSize', 6);
%     xlabel('Position x');
%     ylabel('Temperature u(x,t)');
%     title(sprintf('MATLAB Solution at Final Time (t = %.2f s)', T_final));
%     grid on;
%     fig2_file = fullfile(script_dir, 'matlab_final_temperature.png');
%     saveas(gcf, fig2_file);
%     fprintf('Saved final temperature plot to %s\n', fig2_file);
% end

%% Display statistics
fprintf('\n');
fprintf('=============================================================\n');
fprintf('MATLAB SOLUTION STATISTICS\n');
fprintf('=============================================================\n');
fprintf('Initial temperature range: [%.6f, %.6f]\n', min(u_matlab(1,:)), max(u_matlab(1,:)));
fprintf('Final temperature range: [%.6f, %.6f]\n', min(u_matlab(end,:)), max(u_matlab(end,:)));
fprintf('Maximum temperature (entire simulation): %.6f\n', max(u_matlab(:)));
fprintf('Minimum temperature (entire simulation): %.6f\n', min(u_matlab(:)));
fprintf('\n');

% Compute decay rate at center
center_initial = u_matlab(1, center_idx);
center_final = u_matlab(end, center_idx);
decay_ratio = center_final / center_initial;
fprintf('Temperature decay at center (x=0.5):\n');
fprintf('  Initial: %.6f\n', center_initial);
fprintf('  Final: %.6f\n', center_final);
fprintf('  Ratio: %.6f\n', decay_ratio);
fprintf('=============================================================\n');

fprintf('\nMATLAB script completed successfully!\n');
fprintf('Next step: Run the Python GNN script to compare results.\n');
