clc, clear, close all;

% 记录总开始时间
total_start_time = tic;

%% 参数设置
n = 83;                      % 振荡器数量
r = 2;                       % 耦合范围
sigma = 2;                   % 固定的成对耦合强度
sigma_delta_values = 0:0.3:2.4;      % 三元耦合强度取值范围

% 重复实验设置
num_repeats = 100;              % 独立实现次数
num_samples_per_repeat = 1600;  % 每次实现的样本数
total_samples = num_repeats * num_samples_per_repeat;

% 无噪声模拟参数
T_sim = 1000;                % 总模拟时间
dt_sim = 0.01;               % 时间步长
sim_steps = T_sim/dt_sim;   % 总步数

% 有序度阈值
order_threshold = 0.99;       % 有序度阈值，大于等于此值视为有序态

%% 开始模拟
fprintf('参数设置:\n');
fprintf('振荡器数量: %d\n', n);
fprintf('耦合范围: %d\n', r);
fprintf('成对耦合强度: %.1f (固定)\n', sigma);
fprintf('三元耦合强度范围: %.1f:0.3:%.1f\n', sigma_delta_values(1), sigma_delta_values(end));
fprintf('重复次数: %d × %d = %d total samples\n', num_repeats, num_samples_per_repeat, total_samples);
fprintf('模拟时间: %.1f秒\n', T_sim);
fprintf('有序度阈值: %.2f\n', order_threshold);

% 初始化并行环境
if isempty(gcp('nocreate'))
    parpool('local');
end

% 初始化结果数组 - 存储每个sigma_delta下不同扭曲数的占比
% 存储每次重复的结果
q_0_all_repeats = zeros(length(sigma_delta_values), num_repeats);
q_1_all_repeats = zeros(length(sigma_delta_values), num_repeats);
q_2_all_repeats = zeros(length(sigma_delta_values), num_repeats);
q_3_all_repeats = zeros(length(sigma_delta_values), num_repeats);
q_ge_4_all_repeats = zeros(length(sigma_delta_values), num_repeats);

% 最终的均值和标准差
q_0_mean = zeros(size(sigma_delta_values));
q_0_std = zeros(size(sigma_delta_values));
q_1_mean = zeros(size(sigma_delta_values));
q_1_std = zeros(size(sigma_delta_values));
q_2_mean = zeros(size(sigma_delta_values));
q_2_std = zeros(size(sigma_delta_values));
q_3_mean = zeros(size(sigma_delta_values));
q_3_std = zeros(size(sigma_delta_values));
q_ge_4_mean = zeros(size(sigma_delta_values));
q_ge_4_std = zeros(size(sigma_delta_values));

% 对每个sigma_delta值进行模拟
for delta_idx = 1:length(sigma_delta_values)
    sigma_delta = sigma_delta_values(delta_idx);
    fprintf('\n模拟 σ_Δ = %.1f [%d/%d]...\n', sigma_delta, delta_idx, length(sigma_delta_values));
    
    % 记录开始时间
    sim_start_time = tic;
    
    % 对每次重复进行模拟
    for rep = 1:num_repeats
        % 初始化存储该次重复的所有样本的扭曲数和有序度
        all_winding_numbers = zeros(num_samples_per_repeat, 1);
        all_orders = zeros(num_samples_per_repeat, 1);
        
        % 批处理并行计算
        batch_size = 1000;
        num_batches = ceil(num_samples_per_repeat / batch_size);
        
        for batch = 1:num_batches
            current_batch_size = min(batch_size, num_samples_per_repeat - (batch-1)*batch_size);
            batch_winding = zeros(current_batch_size, 1);
            batch_order = zeros(current_batch_size, 1);
            
            parfor i = 1:current_batch_size
                % 随机初始相位
                theta = 2*pi*rand(n, 1) - pi;
                
                % 无噪声模拟
                for t = 1:sim_steps
                    dtheta = compute_interactions(theta, n, r, sigma, sigma_delta);
                    theta = theta + dtheta * dt_sim;
                    theta = mod(theta + pi, 2*pi) - pi;
                end
                
                % 计算最终状态的有序度和扭曲数
                batch_order(i) = calculate_order(theta, r);
                batch_winding(i) = calculate_winding_number(theta);
            end
            
            % 存储结果
            start_idx = (batch-1)*batch_size + 1;
            end_idx = start_idx + current_batch_size - 1;
            all_orders(start_idx:end_idx) = batch_order;
            all_winding_numbers(start_idx:end_idx) = batch_winding;
        end
        
        % 筛选有序态样本
        ordered_samples = all_orders >= order_threshold;
        ordered_windings = all_winding_numbers(ordered_samples);
        num_ordered = sum(ordered_samples);
        
        if num_ordered > 0
            % 计算各扭曲数在有序态中的占比
            abs_windings = abs(ordered_windings);
            q_0_all_repeats(delta_idx, rep) = sum(abs_windings == 0) / num_ordered;
            q_1_all_repeats(delta_idx, rep) = sum(abs_windings == 1) / num_ordered;
            q_2_all_repeats(delta_idx, rep) = sum(abs_windings == 2) / num_ordered;
            q_3_all_repeats(delta_idx, rep) = sum(abs_windings == 3) / num_ordered;
            q_ge_4_all_repeats(delta_idx, rep) = sum(abs_windings >= 4) / num_ordered;
        else
            % 如果没有有序态样本，占比都为0
            q_0_all_repeats(delta_idx, rep) = 0;
            q_1_all_repeats(delta_idx, rep) = 0;
            q_2_all_repeats(delta_idx, rep) = 0;
            q_3_all_repeats(delta_idx, rep) = 0;
            q_ge_4_all_repeats(delta_idx, rep) = 0;
        end
        
        fprintf('  Repeat %d/%d, Ordered: %d/%d\r', rep, num_repeats, num_ordered, num_samples_per_repeat);
    end
    
    fprintf('\n');
    
    % 计算该sigma_delta下的均值和标准差
    q_0_mean(delta_idx) = mean(q_0_all_repeats(delta_idx, :));
    q_0_std(delta_idx) = std(q_0_all_repeats(delta_idx, :));
    q_1_mean(delta_idx) = mean(q_1_all_repeats(delta_idx, :));
    q_1_std(delta_idx) = std(q_1_all_repeats(delta_idx, :));
    q_2_mean(delta_idx) = mean(q_2_all_repeats(delta_idx, :));
    q_2_std(delta_idx) = std(q_2_all_repeats(delta_idx, :));
    q_3_mean(delta_idx) = mean(q_3_all_repeats(delta_idx, :));
    q_3_std(delta_idx) = std(q_3_all_repeats(delta_idx, :));
    q_ge_4_mean(delta_idx) = mean(q_ge_4_all_repeats(delta_idx, :));
    q_ge_4_std(delta_idx) = std(q_ge_4_all_repeats(delta_idx, :));
    
    sim_time = toc(sim_start_time);
    fprintf('完成 σ_Δ=%.1f: 用时 %.2f秒\n', sigma_delta, sim_time);
    fprintf('  |q|=0: %.4f ± %.4f\n', q_0_mean(delta_idx), q_0_std(delta_idx));
    fprintf('  |q|=1: %.4f ± %.4f\n', q_1_mean(delta_idx), q_1_std(delta_idx));
    fprintf('  |q|=2: %.4f ± %.4f\n', q_2_mean(delta_idx), q_2_std(delta_idx));
end

% 计算总运行时间
total_time = toc(total_start_time);
fprintf('\n所有模拟完成，总运行时间: %.2f秒 (%.2f分钟)\n', total_time, total_time/60);

%% 绘制结果（美化版，带误差棒）
figure('Position', [100, 100, 1200, 800], 'Color', 'white');

% 定义颜色方案 - 使用科学配色
main_colors = [
    31, 119, 180;    % 蓝色 (|q| = 0)
    44, 160, 44;     % 绿色 (|q| = 1)
    148, 103, 189;   % 紫色 (|q| = 2)
    227, 119, 194;   % 粉色 (|q| = 3)
    214, 39, 40;     % 红色 (|q| >= 4)
] / 255;

% 生成标记内部的较淡填充色
light_colors = main_colors + 0.5 * (1 - main_colors);

% 定义标记样式
marker_styles = {'o', 's', '^', 'd', 'v'};
marker_sizes = [12, 12, 12, 12, 12];

hold on;

% 先绘制所有的平滑曲线
if length(sigma_delta_values) >= 3
    finer_x = linspace(min(sigma_delta_values), max(sigma_delta_values), 200);
    
    q_0_interp = interp1(sigma_delta_values, q_0_mean, finer_x, 'pchip');
    q_1_interp = interp1(sigma_delta_values, q_1_mean, finer_x, 'pchip');
    q_2_interp = interp1(sigma_delta_values, q_2_mean, finer_x, 'pchip');
    q_3_interp = interp1(sigma_delta_values, q_3_mean, finer_x, 'pchip');
    q_ge_4_interp = interp1(sigma_delta_values, q_ge_4_mean, finer_x, 'pchip');
    
    h1 = plot(finer_x, q_0_interp, '-', 'Color', main_colors(1,:), 'LineWidth', 3.5, 'DisplayName', '|q| = 0');
    h2 = plot(finer_x, q_1_interp, '-', 'Color', main_colors(2,:), 'LineWidth', 3.5, 'DisplayName', '|q| = 1');
    h3 = plot(finer_x, q_2_interp, '-', 'Color', main_colors(3,:), 'LineWidth', 3.5, 'DisplayName', '|q| = 2');
    h4 = plot(finer_x, q_3_interp, '-', 'Color', main_colors(4,:), 'LineWidth', 3.5, 'DisplayName', '|q| = 3');
    h5 = plot(finer_x, q_ge_4_interp, '-', 'Color', main_colors(5,:), 'LineWidth', 3.5, 'DisplayName', '|q| \geq 4');
else
    h1 = plot(sigma_delta_values, q_0_mean, '-', 'Color', main_colors(1,:), 'LineWidth', 3.5, 'DisplayName', '|q| = 0');
    h2 = plot(sigma_delta_values, q_1_mean, '-', 'Color', main_colors(2,:), 'LineWidth', 3.5, 'DisplayName', '|q| = 1');
    h3 = plot(sigma_delta_values, q_2_mean, '-', 'Color', main_colors(3,:), 'LineWidth', 3.5, 'DisplayName', '|q| = 2');
    h4 = plot(sigma_delta_values, q_3_mean, '-', 'Color', main_colors(4,:), 'LineWidth', 3.5, 'DisplayName', '|q| = 3');
    h5 = plot(sigma_delta_values, q_ge_4_mean, '-', 'Color', main_colors(5,:), 'LineWidth', 3.5, 'DisplayName', '|q| \geq 4');
end

% 绘制数据点和误差棒
errorbar(sigma_delta_values, q_0_mean, q_0_std, marker_styles{1}, 'MarkerSize', marker_sizes(1), ...
    'MarkerFaceColor', light_colors(1,:), 'MarkerEdgeColor', main_colors(1,:), ...
    'Color', main_colors(1,:), 'LineWidth', 2.5, 'HandleVisibility', 'off', 'CapSize', 8);
errorbar(sigma_delta_values, q_1_mean, q_1_std, marker_styles{2}, 'MarkerSize', marker_sizes(2), ...
    'MarkerFaceColor', light_colors(2,:), 'MarkerEdgeColor', main_colors(2,:), ...
    'Color', main_colors(2,:), 'LineWidth', 2.5, 'HandleVisibility', 'off', 'CapSize', 8);
errorbar(sigma_delta_values, q_2_mean, q_2_std, marker_styles{3}, 'MarkerSize', marker_sizes(3), ...
    'MarkerFaceColor', light_colors(3,:), 'MarkerEdgeColor', main_colors(3,:), ...
    'Color', main_colors(3,:), 'LineWidth', 2.5, 'HandleVisibility', 'off', 'CapSize', 8);
errorbar(sigma_delta_values, q_3_mean, q_3_std, marker_styles{4}, 'MarkerSize', marker_sizes(4), ...
    'MarkerFaceColor', light_colors(4,:), 'MarkerEdgeColor', main_colors(4,:), ...
    'Color', main_colors(4,:), 'LineWidth', 2.5, 'HandleVisibility', 'off', 'CapSize', 8);
errorbar(sigma_delta_values, q_ge_4_mean, q_ge_4_std, marker_styles{5}, 'MarkerSize', marker_sizes(5), ...
    'MarkerFaceColor', light_colors(5,:), 'MarkerEdgeColor', main_colors(5,:), ...
    'Color', main_colors(5,:), 'LineWidth', 2.5, 'HandleVisibility', 'off', 'CapSize', 8);

hold off;

% 设置坐标轴和标签
xlabel('Three-Body Coupling Strength (\sigma_{\Delta})', 'FontSize', 20, 'FontWeight', 'bold');
ylabel('Fraction in Ordered States', 'FontSize', 20, 'FontWeight', 'bold');
title(sprintf('Winding Number Distribution in Ordered States (\\sigma = %.1f)', sigma), ...
    'FontSize', 22, 'FontWeight', 'bold');

% 添加副标题（使用text函数）
text(0.5, 1.02, sprintf('n = %d, r = %d, %d repeats × %d samples, t = %.0f s', ...
    n, r, num_repeats, num_samples_per_repeat, T_sim), ...
    'Units', 'normalized', 'HorizontalAlignment', 'center', 'FontSize', 14);

% 设置美化的图例
leg = legend([h1, h2, h3, h4, h5], 'Location', 'best', 'FontSize', 18, 'FontWeight', 'bold');
leg.Box = 'on';
leg.EdgeColor = [0.3, 0.3, 0.3];
leg.LineWidth = 1.5;

% 尝试设置图例背景透明度
try
    leg.BoxFace.Alpha = 0.95;
catch
    % 如果不支持就跳过
end

% 设置坐标轴范围
xlim([min(sigma_delta_values) - 0.2, max(sigma_delta_values) + 0.2]);
ylim([0, 0.6]);

% 美化坐标轴
set(gca, 'FontSize', 18, 'FontWeight', 'bold', ...
    'LineWidth', 2.0, ...
    'Box', 'on', ...
    'TickDir', 'out');

% 添加网格
grid on;
set(gca, 'GridLineStyle', '-', 'GridAlpha', 0.25);
set(gca, 'MinorGridLineStyle', ':', 'MinorGridAlpha', 0.15);
set(gca, 'XMinorTick', 'on', 'YMinorTick', 'on');

% 调整图表边距
set(gca, 'Position', [0.10, 0.12, 0.82, 0.78]);

% 优化渲染
set(gcf, 'Renderer', 'painters');

% 保存数据
save('winding_distribution_in_ordered_states.mat', 'sigma', 'sigma_delta_values', ...
    'q_0_mean', 'q_0_std', 'q_1_mean', 'q_1_std', 'q_2_mean', 'q_2_std', ...
    'q_3_mean', 'q_3_std', 'q_ge_4_mean', 'q_ge_4_std', ...
    'q_0_all_repeats', 'q_1_all_repeats', 'q_2_all_repeats', 'q_3_all_repeats', 'q_ge_4_all_repeats');

% 输出结果表格
fprintf('\n结果摘要（各扭曲数在有序态中的占比，mean ± std）:\n');
fprintf('σ_Δ\t|q|=0\t\t|q|=1\t\t|q|=2\t\t|q|=3\t\t|q|≥4\n');
fprintf(repmat('-', 1, 80));
fprintf('\n');
for delta_idx = 1:length(sigma_delta_values)
    fprintf('%.1f\t%.4f±%.4f\t%.4f±%.4f\t%.4f±%.4f\t%.4f±%.4f\t%.4f±%.4f\n', ...
        sigma_delta_values(delta_idx), ...
        q_0_mean(delta_idx), q_0_std(delta_idx), ...
        q_1_mean(delta_idx), q_1_std(delta_idx), ...
        q_2_mean(delta_idx), q_2_std(delta_idx), ...
        q_3_mean(delta_idx), q_3_std(delta_idx), ...
        q_ge_4_mean(delta_idx), q_ge_4_std(delta_idx));
end

%% 辅助函数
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

function p_order = calculate_order(theta, r)
    n = length(theta);
    local_order = zeros(n, 1);
    
    for j = 1:n
        local_sum = 0;
        for k = j-r:j+r
            k_idx = mod(k-1, n) + 1;
            local_sum = local_sum + exp(1i*theta(k_idx));
        end
        local_order(j) = abs(local_sum/(2*r+1));
    end
    
    disordered_count = sum(local_order < 0.85);
    p_order = 1 - disordered_count/n;
end

function winding_number = calculate_winding_number(theta)
    n = length(theta);
    phase_diffs = zeros(n, 1);
    for i = 1:n-1
        phase_diffs(i) = mod(theta(i+1) - theta(i) + pi, 2*pi) - pi;
    end
    phase_diffs(n) = mod(theta(1) - theta(n) + pi, 2*pi) - pi;
    winding_number = round(sum(phase_diffs) / (2*pi));
end