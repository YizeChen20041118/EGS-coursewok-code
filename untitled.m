clear all; close all;

%% Load data
data = readtable('caseB_grid_battery_market_hourly.csv');
price  = data.day_ahead_price_gbp_per_mwh / 1000; % GBP/MWh -> GBP/kWh
carbon = data.carbon_intensity_kg_per_kwh_optional;
T = length(price); % 1440 hours

%% Battery parameters
E_max    = 2000;   % kWh
E_min    = 0;      % kWh
P_max    = 1000;   % kW
eta      = 0.938;  % sqrt(0.88) round-trip efficiency
SOC_init = 1000;   % kWh, 50% initial SOC

%% Decision variables: x = [P_ch(1..T), P_dis(1..T), u(1..T)]
% u(t)=1: charging, u(t)=0: discharging
intcon = (2*T+1):(3*T);

%% Objective: minimise cost = P_ch*price - P_dis*price
f = [price; -price; zeros(T,1)];

%% Variable bounds
lb = zeros(3*T, 1);
ub = [P_max*ones(T,1); P_max*ones(T,1); ones(T,1)];

%% Constraints
L = tril(ones(T));

% SOC <= E_max
A1 = [eta*L, -L/eta, zeros(T,T)];
b1 = (E_max - SOC_init)*ones(T,1);

% SOC >= 0
A2 = [-eta*L, L/eta, zeros(T,T)];
b2 = SOC_init*ones(T,1);

% P_ch <= P_max * u
A3 = [eye(T), zeros(T,T), -P_max*eye(T)];
b3 = zeros(T,1);

% P_dis <= P_max * (1-u)
A4 = [zeros(T,T), eye(T), P_max*eye(T)];
b4 = P_max*ones(T,1);

A = [A1; A2; A3; A4];
b = [b1; b2; b3; b4];

%% Terminal SOC constraint: SOC(T) = SOC_init
Aeq = [eta*ones(1,T), -ones(1,T)/eta, zeros(1,T)];
beq = 0;

%% Solve
options = optimoptions('intlinprog', 'Display', 'iter', ...
    'RelativeGapTolerance', 0.05);
[x, fval, exitflag] = intlinprog(f, intcon, A, b, Aeq, beq, lb, ub, options);

if exitflag ~= 1 && exitflag ~= 2
    warning('Solver did not fully converge, exitflag=%d', exitflag);
end

%% Extract results
P_ch   = x(1:T);
P_dis  = x(T+1:2*T);
SOC    = SOC_init + eta*cumsum(P_ch) - cumsum(P_dis)/eta;
profit = sum((P_dis - P_ch) .* price);

fprintf('========= Results =========\n');
fprintf('Total profit: GBP %.2f\n', profit);
fprintf('Terminal SOC: %.2f kWh (initial: %.2f kWh)\n', SOC(end), SOC_init);
fprintf('Total charged: %.2f MWh\n', sum(P_ch)/1000);
fprintf('Total discharged: %.2f MWh\n', sum(P_dis)/1000);

%% Verification
fprintf('\n========= Verification =========\n');
fprintf('SOC violations: %d\n',                sum(SOC < -1e-6 | SOC > E_max+1e-6));
fprintf('Charge power violations: %d\n',        sum(P_ch < -1e-6 | P_ch > P_max+1e-6));
fprintf('Discharge power violations: %d\n',     sum(P_dis < -1e-6 | P_dis > P_max+1e-6));
fprintf('Simultaneous charge/discharge: %d\n',  sum(P_ch > 1e-6 & P_dis > 1e-6));
fprintf('Max energy balance error: %.6f kWh\n', max(abs(SOC-(SOC_init+eta*cumsum(P_ch)-cumsum(P_dis)/eta))));
fprintf('Unit check: 1 GBP/MWh = %.4f GBP/kWh\n', 1/1000);

%% Daily profit
daily_profit = zeros(60,1);
for d = 1:60
    idx = (d-1)*24+1:d*24;
    daily_profit(d) = sum((P_dis(idx)-P_ch(idx)).*price(idx));
end
fprintf('Average daily profit: GBP %.2f\n', mean(daily_profit));
fprintf('Best day: GBP %.2f (day %d)\n',  max(daily_profit), find(daily_profit==max(daily_profit)));
fprintf('Worst day: GBP %.2f (day %d)\n', min(daily_profit), find(daily_profit==min(daily_profit)));

%% Plots
time = (1:T)';
figure('Position',[100 100 1000 900]);

subplot(4,1,1);
plot(time, price*1000, 'k'); grid on;
xlabel('Time (hours)'); ylabel('GBP/MWh');
title('Day-Ahead Electricity Price');

subplot(4,1,2);
plot(time, P_ch, 'b', time, P_dis, 'r'); grid on;
legend('Charge P_{ch}', 'Discharge P_{dis}');
xlabel('Time (hours)'); ylabel('Power (kW)');
title('Charge/Discharge Power');

subplot(4,1,3);
plot(time, SOC, 'b'); grid on;
yline(E_max, 'r--', 'SOC Upper Limit');
yline(E_min, 'r--', 'SOC Lower Limit');
xlabel('Time (hours)'); ylabel('SOC (kWh)');
title('Battery State of Charge (SOC)');

subplot(4,1,4);
bar(1:60, daily_profit, 'FaceColor',[0.2 0.5 0.8]); grid on;
yline(mean(daily_profit),'r--',sprintf('Mean GBP %.0f/day',mean(daily_profit)));
xlabel('Day'); ylabel('Profit (GBP)');
title('Daily Profit Distribution');

%% Save
save('results.mat','P_ch','P_dis','SOC','profit','daily_profit','price','carbon');
%% Save figures
saveas(gcf, 'base_case_results.png');