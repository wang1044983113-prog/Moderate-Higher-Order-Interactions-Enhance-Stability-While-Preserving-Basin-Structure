

clc, clear, close all;

% 记录总体开始时间
total_tic = tic;

% 检查并行计算工具箱是否可用，尝试创建并行池
try
    poolobj = gcp('nocreate');
    if isempty(poolobj)
        parpool; % 创建默认大小的并行池
    end
    fprintf('并行计算已启用，使用 %d 个工作线程\n', poolobj.NumWorkers);
catch
    warning('无法启用并行计算，请确保已安装Parallel Computing Toolbox');
end

% 参数设置
n = 83;          % 振荡器数量
r = 2;           % 耦合范围
sigma = 2;       % 成对耦合强度

% 目标扭曲数设置（绝对值）
target_winding_number = 2;  % 可以修改为0, 1, 2等，会自动包含±扭曲数

% 多个三元耦合强度比较（可修改这个数组）
sigma_delta_values = [0, 0.5, 1, 1.5, 2];
num_sigma_delta = length(sigma_delta_values);

prep_time = 0;     % 无噪声状态准备时间（确保收敛）
max_sim_time = 10000; % 最大模拟时间（计算离出时间）
dt = 0.01;           % 时间步长
prep_steps = prep_time/dt;
max_steps = max_sim_time/dt;

% 新离出条件参数
no_noise_time = 100;    % 去掉噪声后计算的时间
no_noise_steps = no_noise_time/dt;
% 离出条件：扭曲数绝对值不等于目标扭曲数绝对值

% 检测间隔设置
detect_interval = 1;  % 每1秒检测一次状态
detect_steps = round(detect_interval/dt);

% 设置噪声强度范围
inv_D_squared_min = 1/(0.62^2); 
inv_D_squared_max = 1/(0.7^2);  
num_D_values = 8;

% 创建均匀分布的1/D²值
inv_D_squared_values = linspace(inv_D_squared_min, inv_D_squared_max, num_D_values);

% 计算对应的D值
D_values = 1 ./ sqrt(inv_D_squared_values);

% 样本数量
num_samples = 1600;  % 每个条件的样本数量

% 存储不同sigma_delta值的结果
mean_exit_time_all = zeros(num_sigma_delta, length(D_values));
std_exit_time_all = zeros(num_sigma_delta, length(D_values));
valid_samples_all = zeros(num_sigma_delta, length(D_values));
all_exit_times_data = cell(num_sigma_delta, length(D_values));

% 对每个sigma_delta值进行模拟
for sd_idx = 1:num_sigma_delta
    sigma_delta = sigma_delta_values(sd_idx);
    fprintf('\n\n===== 开始计算 sigma_delta = %.1f 的情况 (%d/%d) =====\n\n', ...
            sigma_delta, sd_idx, num_sigma_delta);
    
    % 存储平均首次离出时间数据
    mean_exit_time = zeros(size(D_values));
    std_exit_time = zeros(size(D_values));
    valid_samples = zeros(size(D_values));
    
    if target_winding_number == 0
        fprintf('第一阶段：生成扭曲数为 %d 的初始状态样本...\n', target_winding_number);
    else
        fprintf('第一阶段：生成扭曲数为 ±%d 的初始状态样本...\n', target_winding_number);
    end
    prep_tic = tic;
    
    % 生成指定扭曲数的初始状态样本
    winding_samples = cell(num_samples, 1);
    
    % 生成样本
    for sample_idx = 1:num_samples
        % 生成具有指定扭曲数的初始相位（随机全局相位，随机±符号）
        [initial_phases, actual_winding] = generate_winding_state(n, target_winding_number);
        
        % 无噪声系统演化，确保状态稳定且保持在该扭曲数
        theta_final = stabilize_winding_state(initial_phases, n, r, sigma, sigma_delta, prep_steps, dt);
        
        % 验证最终扭曲数
        final_winding = calculate_winding_number(theta_final);
        
        % 存储结果
        winding_samples{sample_idx} = struct('theta_final', theta_final, ...
                                             'initial_winding', actual_winding, ...
                                             'final_winding', final_winding);
    end
    
    prep_time_elapsed = toc(prep_tic);
    fprintf('样本生成完成，用时 %.2f 秒。生成 %d 个样本。\n', prep_time_elapsed, num_samples);
    
    % 验证生成的样本质量
    initial_winding_values = cellfun(@(x) x.initial_winding, winding_samples);
    final_winding_values = cellfun(@(x) x.final_winding, winding_samples);
    
    fprintf('初始样本扭曲数统计: 平均=%.3f, 最小=%d, 最大=%d\n', ...
        mean(initial_winding_values), min(initial_winding_values), max(initial_winding_values));
    fprintf('稳定后样本扭曲数统计: 平均=%.3f, 最小=%d, 最大=%d\n', ...
        mean(final_winding_values), min(final_winding_values), max(final_winding_values));
    
    if target_winding_number == 0
        fprintf('目标扭曲数 %d 的样本占比: %.1f%%\n', target_winding_number, ...
            100*sum(abs(final_winding_values) == target_winding_number)/num_samples);
    else
        fprintf('目标扭曲数 ±%d 的样本占比: %.1f%% (+%d: %.1f%%, -%d: %.1f%%)\n', ...
            target_winding_number, ...
            100*sum(abs(final_winding_values) == target_winding_number)/num_samples, ...
            target_winding_number, 100*sum(final_winding_values == target_winding_number)/num_samples, ...
            target_winding_number, 100*sum(final_winding_values == -target_winding_number)/num_samples);
    end
    
    % 计算离出时间
    fprintf('\n第二阶段：计算基于扭曲数的离出时间 (噪声强度 %.3f-%.3f):\n', min(D_values), max(D_values));
    fprintf('检测间隔：每 %.1f 秒检测一次状态转变\n', detect_interval);
    if target_winding_number == 0
        fprintf('离出条件：每个时间点去掉噪声，计算 %d 秒后的扭曲数，不为 %d 算离出\n', ...
            no_noise_time, target_winding_number);
    else
        fprintf('离出条件：每个时间点去掉噪声，计算 %d 秒后的扭曲数，绝对值不为 %d 算离出\n', ...
            no_noise_time, target_winding_number);
    end
    
    % 对每个D值进行处理
    for d_idx = 1:length(D_values)
        d_tic = tic;
        
        D = D_values(d_idx);
        fprintf('处理噪声强度 D = %.4f (%d/%d)\n', D, d_idx, length(D_values));
        
        % 计算离出时间
        all_exit_times = zeros(num_samples, 1);
        
        parfor sample_idx = 1:num_samples
            % 获取预先计算的样本
            sample = winding_samples{sample_idx};
            theta_final = sample.theta_final;
            final_winding = sample.final_winding;
            
            % 只处理扭曲数正确的样本
            if abs(final_winding) == target_winding_number
                % 计算基于扭曲数的离出时间
                exit_time = calculate_exit_time_from_winding(theta_final, target_winding_number, ...
                    n, r, sigma, sigma_delta, D, max_steps, dt, no_noise_steps, detect_steps);
                all_exit_times(sample_idx) = exit_time;
            else
                all_exit_times(sample_idx) = NaN;  % 标记为无效样本
            end
        end
        
        % 处理结果 - 只考虑有效离出的样本
        valid_indices = all_exit_times < max_sim_time & ~isnan(all_exit_times);
        valid_exit_times = all_exit_times(valid_indices);
        valid_samples(d_idx) = sum(valid_indices);
        
        % 保存原始有效离出时间数据
        all_exit_times_data{sd_idx, d_idx} = valid_exit_times;
        
        % 计算平均离出时间和标准差
        if valid_samples(d_idx) > 0
            mean_exit_time(d_idx) = mean(valid_exit_times);
            std_exit_time(d_idx) = std(valid_exit_times);
        else
            mean_exit_time(d_idx) = NaN;
            std_exit_time(d_idx) = NaN;
        end
        
        % 记录计算时间
        compute_time_per_D = toc(d_tic);
        
        % 输出进度信息
        if valid_samples(d_idx) > 0
            if target_winding_number == 0
                fprintf('  扭曲数 %d 到其他扭曲数: %d/%d (有效样本/总样本, %.1f%%)\n', ...
                    target_winding_number, valid_samples(d_idx), num_samples, ...
                    100*valid_samples(d_idx)/num_samples);
            else
                fprintf('  扭曲数 ±%d 到其他扭曲数: %d/%d (有效样本/总样本, %.1f%%)\n', ...
                    target_winding_number, valid_samples(d_idx), num_samples, ...
                    100*valid_samples(d_idx)/num_samples);
            end
            fprintf('  平均离出时间 MFPT = %.2f\n', mean_exit_time(d_idx));
        else
            if target_winding_number == 0
                fprintf('  扭曲数 %d 到其他扭曲数: %d/%d (有效样本/总样本, %.1f%%), 平均离出时间 NaN\n', ...
                    target_winding_number, valid_samples(d_idx), num_samples, ...
                    100*valid_samples(d_idx)/num_samples);
            else
                fprintf('  扭曲数 ±%d 到其他扭曲数: %d/%d (有效样本/总样本, %.1f%%), 平均离出时间 NaN\n', ...
                    target_winding_number, valid_samples(d_idx), num_samples, ...
                    100*valid_samples(d_idx)/num_samples);
            end
        end
        fprintf('  计算时间: %.2f 秒\n', compute_time_per_D);
    end
    
    % 存储当前sigma_delta的结果
    mean_exit_time_all(sd_idx, :) = mean_exit_time;
    std_exit_time_all(sd_idx, :) = std_exit_time;
    valid_samples_all(sd_idx, :) = valid_samples;
end

% 记录总计算时间
total_compute_time = toc(total_tic);
fprintf('\n总计算时间: %.2f 秒 (%.2f 分钟, %.2f 小时)\n', ...
    total_compute_time, total_compute_time/60, total_compute_time/3600);

% 绘制结果
fprintf('\n第三阶段：绘制ln(τₑ)与1/D²关系图\n');

% 创建新的横坐标：1/D²
x_new = 1 ./ (D_values.^2);

% 计算主数据点和误差棒
y_new_all = zeros(num_sigma_delta, length(D_values));
y_err_all = zeros(num_sigma_delta, length(D_values));

for sd_idx = 1:num_sigma_delta
    for i = 1:length(D_values)
        if valid_samples_all(sd_idx, i) > 0 && ~isempty(all_exit_times_data{sd_idx, i})
            % 主数据点：先求平均再取对数
            y_new_all(sd_idx, i) = log(mean_exit_time_all(sd_idx, i));
            
            % 误差棒：先取对数再求标准差
            valid_exit_times = all_exit_times_data{sd_idx, i};
            log_exit_times = log(valid_exit_times);
            y_err_all(sd_idx, i) = std(log_exit_times);
        else
            y_new_all(sd_idx, i) = NaN;
            y_err_all(sd_idx, i) = NaN;
        end
    end
end

% 计算拟合参数
p_values = zeros(num_sigma_delta, 2);
R_squared_values = zeros(num_sigma_delta, 1);

for sd_idx = 1:num_sigma_delta
    valid_indices = ~isnan(y_new_all(sd_idx, :));
    x_valid = x_new(valid_indices);
    y_valid = y_new_all(sd_idx, valid_indices);
    
    if length(x_valid) >= 2
        p = polyfit(x_valid, y_valid, 1);
        p_values(sd_idx, :) = p;
        
        SSE = sum((y_valid - polyval(p, x_valid)).^2);
        SST = sum((y_valid - mean(y_valid)).^2);
        R_squared = 1 - SSE/SST;
        R_squared_values(sd_idx) = R_squared;
    end
end

% 创建双坐标轴图形
fig1 = figure('Position', [100, 100, 1200, 700], 'Color', 'white');
set(gcf, 'DefaultAxesFontName', 'Arial');

% 创建颜色方案
main_colors = [
    0.8500, 0.3250, 0.0980;
    0.0, 0.4470, 0.7410;
    0.4660, 0.6740, 0.1880;
    0.9290, 0.6940, 0.1250;
    0.4940, 0.1840, 0.5560;
];

light_colors = main_colors + 0.4 * (1 - main_colors);
bar_colors = main_colors + 0.6 * (1 - main_colors);

marker_styles = {'o', 's', '^', 'd', 'v'};
marker_sizes = [12, 12, 12, 12, 12];

% 创建左坐标轴并绘制主要数据
yyaxis left;
hold on;

h_data = zeros(num_sigma_delta, 1);

% 先绘制拟合线
for sd_idx = 1:num_sigma_delta
    valid_indices = ~isnan(y_new_all(sd_idx, :));
    x_valid = x_new(valid_indices);
    
    if length(x_valid) >= 2
        x_fit = linspace(min(x_valid)*0.98, max(x_valid)*1.02, 100);
        y_fit = polyval(p_values(sd_idx, :), x_fit);
        plot(x_fit, y_fit, '-', 'LineWidth', 3.5, 'Color', main_colors(sd_idx, :));
    end
end

% 绘制数据点
for sd_idx = 1:num_sigma_delta
    valid_indices = ~isnan(y_new_all(sd_idx, :));
    x_valid = x_new(valid_indices);
    y_valid = y_new_all(sd_idx, valid_indices);
    
    if ~isempty(x_valid)
        h_data(sd_idx) = plot(x_valid, y_valid, marker_styles{sd_idx}, ...
            'MarkerSize', marker_sizes(sd_idx), ...
            'MarkerFaceColor', light_colors(sd_idx, :), ...
            'MarkerEdgeColor', main_colors(sd_idx, :), ...
            'Color', main_colors(sd_idx, :), ...
            'LineWidth', 2.5, ...
            'LineStyle', 'none');
    end
end

% 设置左坐标轴
ylabel('ln(\tau_e)', 'FontSize', 22);
set(gca, 'YColor', 'k', 'FontSize', 20);

% 切换到右坐标轴绘制误差柱状图
yyaxis right;
hold on;

bar_width = (max(x_new) - min(x_new)) / (length(x_new) * 10);
group_width = bar_width * num_sigma_delta;

for i = 1:length(x_new)
    start_pos = x_new(i) - group_width/2 + bar_width/2;
    for sd_idx = 1:num_sigma_delta
        if ~isnan(y_err_all(sd_idx, i))
            bar_pos = start_pos + (sd_idx-1) * bar_width;
            h_bar = bar(bar_pos, y_err_all(sd_idx, i), bar_width, ...
                'FaceColor', bar_colors(sd_idx, :), ...
                'EdgeColor', main_colors(sd_idx, :), ...
                'LineWidth', 1.0);
            try
                h_bar.FaceAlpha = 0.6;
            catch
            end
        end
    end
end

% 设置右坐标轴
ylabel('Standard Deviation of ln(\tau_e)', 'FontSize', 22, 'Color', [0.0, 0.3, 0.7]);
set(gca, 'YColor', [0.0, 0.3, 0.7], 'FontSize', 20);
ylim([0, 6]);

% 重新激活左坐标轴
yyaxis left;

% 设置x轴
xlabel('1/D^2', 'FontSize', 22);
xlim([min(x_new)*0.97, max(x_new)*1.03]);

% 设置图表标题
if target_winding_number == 0
    title(sprintf('ln(\\tau_e) vs. 1/D^2: Winding Number %d to Others (\\sigma = %.1f)', ...
        target_winding_number, sigma), 'FontSize', 18);
else
    title(sprintf('ln(\\tau_e) vs. 1/D^2: Winding Number ±%d to Others (\\sigma = %.1f)', ...
        target_winding_number, sigma), 'FontSize', 18);
end

% 美化图表外观
box on;
set(gca, 'FontSize', 20, ...
    'LineWidth', 1.5, ...
    'TickDir', 'out', ...
    'GridAlpha', 0.3, ...
    'MinorGridAlpha', 0.15);

grid on;
set(gca, 'GridLineStyle', '-', 'GridAlpha', 0.2);

% 添加图例
legend_str = cell(num_sigma_delta, 1);
for sd_idx = 1:num_sigma_delta
    if ~isnan(p_values(sd_idx, 1))
        legend_str{sd_idx} = sprintf('\\sigma_{\\Delta} = %.1f (k = %.3f)', ...
            sigma_delta_values(sd_idx), p_values(sd_idx, 1));
    else
        legend_str{sd_idx} = sprintf('\\sigma_{\\Delta} = %.1f', sigma_delta_values(sd_idx));
    end
end

leg = legend(h_data, legend_str, 'Location', 'best', 'FontSize', 16);
leg.Box = 'on';
leg.EdgeColor = [0.3, 0.3, 0.3];
leg.LineWidth = 1.2;

try
    leg.BoxFace.Alpha = 0.9;
catch
end

set(gca, 'Position', [0.08, 0.12, 0.75, 0.8]);

% 显示拟合结果
if target_winding_number == 0
    fprintf('\n不同sigma_delta值的拟合结果对比 (sigma = %.1f, 初始扭曲数 = %d)：\n', ...
        sigma, target_winding_number);
else
    fprintf('\n不同sigma_delta值的拟合结果对比 (sigma = %.1f, 初始扭曲数 = ±%d)：\n', ...
        sigma, target_winding_number);
end
fprintf('-----------------------------------\n');
for sd_idx = 1:num_sigma_delta
    fprintf('sigma_delta = %.1f:\n', sigma_delta_values(sd_idx));
    if ~isnan(p_values(sd_idx, 1))
        fprintf('  ln(τₑ) = %.4f + %.4f·(1/D²)\n', p_values(sd_idx, 2), p_values(sd_idx, 1));
        fprintf('  R² = %.4f\n', R_squared_values(sd_idx));
        fprintf('  斜率 = %.4f\n', p_values(sd_idx, 1));
    else
        fprintf('  数据不足，无法拟合\n');
    end
    fprintf('-----------------------------------\n');
end

fprintf('\n新方法说明:\n');
if target_winding_number == 0
    fprintf('- 初始条件: 扭曲数为 %d，随机全局相位\n', target_winding_number);
    fprintf('- 离出条件: 去掉噪声%d秒后，扭曲数不为 %d\n', no_noise_time, target_winding_number);
else
    fprintf('- 初始条件: 扭曲数为 ±%d，随机全局相位，随机±符号\n', target_winding_number);
    fprintf('- 离出条件: 去掉噪声%d秒后，扭曲数绝对值不为 %d\n', no_noise_time, target_winding_number);
end
fprintf('- 检测间隔: 每%.1f秒检测一次\n', detect_interval);

%% ============= 辅助函数 =============

% 生成具有指定扭曲数的初始状态（通过随机全局相位）
function [initial_phases, actual_winding] = generate_winding_state(n, target_winding)
    % 随机全局相位，从[-π, π]均匀分布
    Phi = 2*pi*rand() - pi;
    
    % 对于非零扭曲数，随机选择正负号
    if target_winding == 0
        actual_winding = 0;
    else
        % 50%概率选择+target_winding或-target_winding
        if rand() < 0.5
            actual_winding = target_winding;
        else
            actual_winding = -target_winding;
        end
    end
    
    % 生成扭曲态：θ_i = 2πq(i-1)/n + Φ
    initial_phases = zeros(n, 1);
    for i = 1:n
        initial_phases(i) = 2*pi*actual_winding*(i-1)/n + Phi;
    end
    
    % 归一化到[-π, π]
    initial_phases = mod(initial_phases + pi, 2*pi) - pi;
end

% 稳定初始状态（保持扭曲数）
function final_theta = stabilize_winding_state(initial_phases, n, r, sigma, sigma_delta, steps, dt)
    theta = initial_phases;
    
    for t = 1:steps
        dtheta = compute_interactions(theta, n, r, sigma, sigma_delta);
        theta = theta + dtheta * dt;
        theta = mod(theta + pi, 2*pi) - pi;
    end
    
    final_theta = theta;
end

% 计算从指定扭曲数离出的时间
function exit_time = calculate_exit_time_from_winding(initial_theta, target_winding, n, r, sigma, sigma_delta, D, max_steps, dt, no_noise_steps, detect_steps)
    theta = initial_theta;
    exit_time = max_steps * dt;  % 默认为最大模拟时间
    
    t = 1;
    while t <= max_steps
        % 模拟detect_steps步
        for i = 1:min(detect_steps, max_steps-t+1)
            dtheta = compute_interactions(theta, n, r, sigma, sigma_delta);
            noise = D * sqrt(2 * dt) * randn(n, 1);
            theta = theta + dtheta * dt + noise;
            theta = mod(theta + pi, 2*pi) - pi;
        end
        
        t = t + detect_steps;
        
        % 检查离出条件：复制当前状态，去掉噪声演化
        theta_no_noise = theta;
        
        for i = 1:no_noise_steps
            dtheta = compute_interactions(theta_no_noise, n, r, sigma, sigma_delta);
            theta_no_noise = theta_no_noise + dtheta * dt;
            theta_no_noise = mod(theta_no_noise + pi, 2*pi) - pi;
        end
        
        % 计算扭曲数
        winding_number = calculate_winding_number(theta_no_noise);
        
        % 检查是否离出（扭曲数绝对值改变）
        if abs(winding_number) ~= target_winding
            exit_time = (t - detect_steps) * dt;
            break;
        end
    end
end

% 计算相互作用
function dtheta = compute_interactions(theta, n, r, sigma, sigma_delta)
    dtheta = zeros(n, 1);
    
    for i = 1:n
        % 成对相互作用
        pair_interaction = 0;
        for j = i-r:i+r
            j_idx = mod(j-1, n) + 1;
            if j_idx ~= i
                pair_interaction = pair_interaction + sin(theta(j_idx) - theta(i));
            end
        end
        pair_interaction = sigma * pair_interaction / (2*r);
        
        % 三元相互作用
        triad_interaction = 0;
        count = 0;
        for j = i-r:i+r
            for k = i-r:i+r
                j_idx = mod(j-1, n) + 1;
                k_idx = mod(k-1, n) + 1;
                if j_idx ~= i && k_idx ~= i && j_idx ~= k_idx
                    triad_interaction = triad_interaction + sin(theta(j_idx) + theta(k_idx) - 2*theta(i));
                    count = count + 1;
                end
            end
        end
        if count > 0
            triad_interaction = sigma_delta * triad_interaction / (2*r*(2*r-1));
        end
        
        dtheta(i) = pair_interaction + triad_interaction;
    end
end

% 计算扭曲数
function winding_number = calculate_winding_number(theta)
    n = length(theta);
    phase_diffs = zeros(n, 1);
    for i = 1:n-1
        phase_diffs(i) = mod(theta(i+1) - theta(i) + pi, 2*pi) - pi;
    end
    phase_diffs(n) = mod(theta(1) - theta(n) + pi, 2*pi) - pi;
    winding_number = round(sum(phase_diffs) / (2*pi));
end