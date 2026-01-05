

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

% 多个三元耦合强度比较（可修改这个数组）
 sigma_delta_values = [ 0, 0.5, 1, 1.5, 2 ];
num_sigma_delta = length(sigma_delta_values);

prep_time = 0;     % 无噪声状态准备时间
max_sim_time = 10000; % 最大模拟时间（计算离出时间）
dt = 0.01;           % 时间步长
prep_steps = prep_time/dt;
max_steps = max_sim_time/dt;

% 新离出条件参数
no_noise_time = 100;    % 去掉噪声后计算的时间
no_noise_steps = no_noise_time/dt;
% 离出条件：扭曲数不为0

% 检测间隔设置
detect_interval = 1;  
detect_steps = round(detect_interval/dt);

% 设置噪声强度范围
% 
inv_D_squared_min = 1/(0.62^2); %r=2
inv_D_squared_max = 1/(0.7^2);  
% inv_D_squared_min = 1/(0.66^2); %r=3
% inv_D_squared_max = 1/(0.74^2);  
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
    
    fprintf('第一阶段：生成同步态初始状态样本...\n');
    prep_tic = tic;
    
    % 生成同步态的初始状态样本
    sync_samples = cell(num_samples, 1);
    
    % 生成同步态样本
    for sample_idx = 1:num_samples
        % 生成同步态初始相位（所有振子相位相等）
        sync_phase = 2*pi*rand() - pi;  % 从[-π, π]随机选择一个相位
        initial_phases = sync_phase * ones(n, 1);  % 所有振子相位相等
        
        % 无噪声系统演化，确保状态稳定
        theta_final = stabilize_initial_state(initial_phases, n, r, sigma, sigma_delta, prep_steps, dt);
        
        % 验证初始扭曲数
        initial_winding = calculate_winding_number(theta_final);
        
        % 存储结果
        sync_samples{sample_idx} = struct('theta_final', theta_final, 'initial_winding', initial_winding);
    end
    
    prep_time_elapsed = toc(prep_tic);
    fprintf('样本生成完成，用时 %.2f 秒。生成 %d 个同步态样本。\n', prep_time_elapsed, num_samples);
    
    % 验证生成的样本质量
    winding_values = cellfun(@(x) x.initial_winding, sync_samples);
    fprintf('生成的同步态样本扭曲数统计: 平均=%.3f, 最小=%d, 最大=%d\n', ...
        mean(winding_values), min(winding_values), max(winding_values));
    
    % 计算从同步态的离出时间
    fprintf('\n第二阶段：计算基于扭曲数的离出时间 (噪声强度 %.3f-%.3f):\n', min(D_values), max(D_values));
    fprintf('检测间隔：每 %.1f 秒检测一次状态转变\n', detect_interval);
    fprintf('离出条件：每个时间点去掉噪声，计算 %d 秒后的扭曲数，不为0算离出\n', no_noise_time);
    
    % 对每个D值进行处理
    for d_idx = 1:length(D_values)
        d_tic = tic;
        
        D = D_values(d_idx);
        fprintf('处理噪声强度 D = %.4f (%d/%d)\n', D, d_idx, length(D_values));
        
        % 计算离出时间
        all_exit_times = zeros(num_samples, 1);
        
        parfor sample_idx = 1:num_samples
            % 获取预先计算的同步态样本
            sample = sync_samples{sample_idx};
            theta_final = sample.theta_final;
            
            % 计算基于扭曲数的离出时间
            exit_time = calculate_exit_time_winding_condition(theta_final, n, r, sigma, sigma_delta, D, max_steps, dt, no_noise_steps, detect_steps);
            
            % 存储结果
            all_exit_times(sample_idx) = exit_time;
        end
        
        % 处理结果 - 只考虑有效离出的样本
        valid_indices = all_exit_times < max_sim_time;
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
            fprintf('  同步态到非零扭曲数: %d/%d (有效样本/总样本, %.1f%%)\n', ...
                valid_samples(d_idx), num_samples, ...
                100*valid_samples(d_idx)/num_samples);
            fprintf('  平均离出时间 MFPT = %.2f\n', mean_exit_time(d_idx));
        else
            fprintf('  同步态到非零扭曲数: %d/%d (有效样本/总样本, %.1f%%), 平均离出时间 NaN\n', ...
                valid_samples(d_idx), num_samples, ...
                100*valid_samples(d_idx)/num_samples);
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
            
            % 误差棒：先取对数再求平均的标准差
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

% 创建双坐标轴图形并美化
fig1 = figure('Position', [100, 100, 1200, 700], 'Color', 'white');
set(gcf, 'DefaultAxesFontName', 'Arial');

% 创建颜色方案 - 主色和对应的较淡颜色
main_colors = [
    0.8500, 0.3250, 0.0980;  % 红橙色
    0.0, 0.4470, 0.7410;     % 蓝色
    0.4660, 0.6740, 0.1880;  % 绿色
    0.9290, 0.6940, 0.1250;  % 黄色
    0.4940, 0.1840, 0.5560;  % 紫色
];

% 生成较淡的填充色（标记内部用）
light_colors = main_colors + 0.4 * (1 - main_colors);  % 向白色混合40%

% 生成误差棒柱状图的背景色（更淡）
bar_colors = main_colors + 0.6 * (1 - main_colors);  % 向白色混合60%

marker_styles = {'o', 's', '^', 'd', 'v'};
marker_sizes = [12, 12, 12, 12, 12];

% 第一步：创建左坐标轴并绘制主要数据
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

% 绘制数据点（美化样式）- 修复版本
for sd_idx = 1:num_sigma_delta
    valid_indices = ~isnan(y_new_all(sd_idx, :));
    x_valid = x_new(valid_indices);
    y_valid = y_new_all(sd_idx, valid_indices);
    
    if ~isempty(x_valid)
        h_data(sd_idx) = plot(x_valid, y_valid, marker_styles{sd_idx}, ...
            'MarkerSize', marker_sizes(sd_idx), ...
            'MarkerFaceColor', light_colors(sd_idx, :), ...  % 较淡的填充色
            'MarkerEdgeColor', main_colors(sd_idx, :), ...   % 主色边框
            'Color', main_colors(sd_idx, :), ...
            'LineWidth', 2.5, ...
            'LineStyle', 'none');
    end
end

% 设置左坐标轴
ylabel('ln(\tau_e)', 'FontSize', 22, 'FontWeight', 'bold');
set(gca, 'YColor', 'k', 'FontSize', 20, 'FontWeight', 'bold');

% 第二步：切换到右坐标轴绘制误差柱状图
yyaxis right;
hold on;

% 计算柱状图位置
bar_width = (max(x_new) - min(x_new)) / (length(x_new) * 10);  % 细柱子
group_width = bar_width * num_sigma_delta;

% 绘制误差柱状图 - 修复版本
for i = 1:length(x_new)
    start_pos = x_new(i) - group_width/2 + bar_width/2;
    for sd_idx = 1:num_sigma_delta
        if ~isnan(y_err_all(sd_idx, i))
            bar_pos = start_pos + (sd_idx-1) * bar_width;
            h_bar = bar(bar_pos, y_err_all(sd_idx, i), bar_width, ...
                'FaceColor', bar_colors(sd_idx, :), ...
                'EdgeColor', main_colors(sd_idx, :), ...
                'LineWidth', 1.0);
            
            % 设置透明度（兼容不同MATLAB版本）
            try
                h_bar.FaceAlpha = 0.6;
            catch
                % 如果不支持FaceAlpha，就跳过透明度设置
            end
        end
    end
end
% 设置右坐标轴
ylabel('Standard Deviation of ln(\tau_e)', 'FontSize', 22, 'FontWeight', 'bold', 'Color', [0.0, 0.3, 0.7]);
set(gca, 'YColor', [0.0, 0.3, 0.7], 'FontSize', 20, 'FontWeight', 'bold');
ylim([0, 6]); 
% 第三步：重新激活左坐标轴进行最终设置
yyaxis left;

% 设置x轴
xlabel('1/D^2', 'FontSize', 22, 'FontWeight', 'bold');
xlim([min(x_new)*0.97, max(x_new)*1.03]);

% 设置图表标题
title('ln(\tau_e) vs. 1/D^2: Synchronous State to Non-zero Winding Number', ...
    'FontSize', 18, 'FontWeight', 'bold');

% 美化图表外观
box on;
set(gca, 'FontSize', 20, 'FontWeight', 'bold', ...
    'LineWidth', 1.5, ...
    'TickDir', 'out', ...
    'GridAlpha', 0.3, ...
    'MinorGridAlpha', 0.15);

% 添加网格
grid on;
set(gca, 'GridLineStyle', '-', 'GridAlpha', 0.2);

% 添加美化的图例
legend_str = cell(num_sigma_delta, 1);
for sd_idx = 1:num_sigma_delta
    if ~isnan(p_values(sd_idx, 1))
        legend_str{sd_idx} = sprintf('\\sigma_{\\Delta} = %.1f (k = %.3f)', ...
            sigma_delta_values(sd_idx), p_values(sd_idx, 1));
    else
        legend_str{sd_idx} = sprintf('\\sigma_{\\Delta} = %.1f', sigma_delta_values(sd_idx));
    end
end

% 创建美化的图例 - 修复版本
leg = legend(h_data, legend_str, 'Location', 'best', 'FontSize', 16, 'FontWeight', 'bold');
leg.Box = 'on';
leg.EdgeColor = [0.3, 0.3, 0.3];
leg.LineWidth = 1.2;

% 尝试设置图例背景透明度
try
    leg.BoxFace.Alpha = 0.9;
catch
    % 如果不支持就跳过
end
% 调整图表边距
set(gca, 'Position', [0.08, 0.12, 0.75, 0.8]);  % 给右轴留更多空间

% 保存结果（注释掉）
save('winding_number_exit_time_resultsr2sigma.mat', ...
    'D_values', 'sigma_delta_values', 'mean_exit_time_all', 'std_exit_time_all', ...
    'valid_samples_all', 'all_exit_times_data', 'p_values', 'R_squared_values', ...
    'no_noise_time', 'n', 'r', 'sigma', 'num_samples', 'total_compute_time');


% 显示拟合结果
fprintf('\n不同sigma_delta值的拟合结果对比：\n');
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
fprintf('- 初始条件: 同步态（所有振子相位相等）\n');
fprintf('- 离出条件: 去掉噪声%d秒后，扭曲数不为0\n', no_noise_time);
fprintf('- 检测间隔: 每%.1f秒检测一次\n', detect_interval);

%% ============= 辅助函数 =============

% 稳定初始状态
function final_theta = stabilize_initial_state(initial_phases, n, r, sigma, sigma_delta, steps, dt)
    theta = initial_phases;
    
    for t = 1:steps
        dtheta = compute_interactions(theta, n, r, sigma, sigma_delta);
        theta = theta + dtheta * dt;
        theta = mod(theta + pi, 2*pi) - pi;
    end
    
    final_theta = theta;
end

% 计算基于扭曲数的离出时间
function exit_time = calculate_exit_time_winding_condition(initial_theta, n, r, sigma, sigma_delta, D, max_steps, dt, no_noise_steps, detect_steps)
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
        
        % 检查离出条件：复制当前状态，去掉噪声演化60秒
        theta_no_noise = theta;
        
        for i = 1:no_noise_steps
            dtheta = compute_interactions(theta_no_noise, n, r, sigma, sigma_delta);
            theta_no_noise = theta_no_noise + dtheta * dt;
            theta_no_noise = mod(theta_no_noise + pi, 2*pi) - pi;
        end
        
        % 计算扭曲数
        winding_number = calculate_winding_number(theta_no_noise);
        
        % 检查是否离出（扭曲数不为0）
        if winding_number ~= 0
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