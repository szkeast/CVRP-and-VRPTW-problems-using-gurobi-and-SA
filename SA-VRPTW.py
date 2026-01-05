import os
import math
import random
import copy
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# 设置字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial']
plt.rcParams['mathtext.fontset'] = 'dejavusans'  # fallback glyphs (minus等符号)
plt.rcParams['axes.unicode_minus'] = False

# ================= 1. 模拟退火算法类 =================

class CVRPTW_SimulatedAnnealing:
    def __init__(self, data_file):
        self.data_file = data_file
        self.dataset_name = os.path.splitext(os.path.basename(data_file))[0]
        self.read_data(data_file)
        
        # SA参数
        self.T_start = 2000     # 初始温度
        self.T_end = 0.1        # 终止温度
        self.alpha = 0.99       # 降温系数
        self.max_iter = 1000    # 每个温度下的迭代次数（外层循环取决于温度变化）
        self.penalty_capacity = 1000  # 容量惩罚权重
        self.penalty_time = 1000      # 时间窗惩罚权重
        
        # 结果存储
        self.best_solution = []  # 解的形式为列表的列表 [[1,2,3], [4,5], ...]
        self.best_cost = float('inf')
        self.routes = {}         # 用于绘图的字典格式
        self.time_records = {}   # 记录到达时间

    def read_data(self, file_path):
        """读取C101格式的数据文件"""
        self.dataset_name = os.path.splitext(os.path.basename(file_path))[0]
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        # 初始化数据容器
        self.coordinates = {}
        self.demand = {}
        self.ready_time = {}
        self.due_date = {}
        self.service_time = {}
        
        # 解析数据
        for line in lines:
            line = line.strip()
            
            # 跳过空行和注释
            if not line or line.startswith('C') or line.startswith('VEHICLE') or line.startswith('NUMBER') or line.startswith('CUSTOMER') or line.startswith('CUST NO.'):
                continue
            
            # 读取车辆信息
            if line.replace(' ', '').isdigit() and len(line.split()) == 2:
                parts = line.split()
                if len(parts) == 2:
                    self.num_vehicles = int(parts[0])
                    self.capacity = int(parts[1])
                continue
            
            # 解析客户数据
            parts = line.split()
            # Solomon 数据行包含 7 个字段：id x y demand ready due service
            if len(parts) >= 7:
                try:
                    cust_id = int(parts[0])
                    x = float(parts[1])
                    y = float(parts[2])
                    demand_val = float(parts[3])
                    ready = float(parts[4])
                    due = float(parts[5])
                    service = float(parts[6])
                    
                    self.coordinates[cust_id] = (x, y)
                    self.demand[cust_id] = demand_val
                    self.ready_time[cust_id] = ready
                    self.due_date[cust_id] = due
                    self.service_time[cust_id] = service
                except:
                    continue
        
        if not self.coordinates:
            raise ValueError(f"未能从文件 {file_path} 解析到客户数据，请检查文件格式或分隔符")
        
        self.num_customers = max(self.coordinates.keys())
        self.customers = list(range(1, self.num_customers + 1))
        
        # 计算距离矩阵
        n = self.num_customers + 1
        self.dist_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                c1 = self.coordinates[i]
                c2 = self.coordinates[j]
                self.dist_matrix[i][j] = np.sqrt((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2)
        
        print(f"成功读取数据: {self.num_customers}个客户, {self.num_vehicles}辆车, 容量={self.capacity}")

    def calculate_route_cost(self, route):
        """计算单条路径的成本：距离 + 惩罚(超载/超时)"""
        dist = 0
        load = 0
        current_time = 0
        penalty = 0
        
        # 从仓库出发
        prev_node = 0
        
        for node in route:
            # 距离
            dist += self.dist_matrix[prev_node][node]
            
            # 载重
            load += self.demand[node]
            
            # 时间窗
            travel_time = self.dist_matrix[prev_node][node]
            arrival_time = current_time + self.service_time.get(prev_node, 0) + travel_time
            # 如果早到，需要等待
            start_service_time = max(arrival_time, self.ready_time[node])
            
            # 检查是否晚到
            if start_service_time > self.due_date[node]:
                penalty += (start_service_time - self.due_date[node]) * self.penalty_time
            
            current_time = start_service_time
            prev_node = node
        
        # 返回仓库
        dist += self.dist_matrix[prev_node][0]
        travel_time = self.dist_matrix[prev_node][0]
        arrival_at_depot = current_time + self.service_time.get(prev_node, 0) + travel_time
        if arrival_at_depot > self.due_date[0]:
             penalty += (arrival_at_depot - self.due_date[0]) * self.penalty_time
        
        # 容量惩罚
        if load > self.capacity:
            penalty += (load - self.capacity) * self.penalty_capacity
            
        return dist, penalty, load, dist # 返回元组，为了方便总成本计算

    def calculate_total_cost(self, solution):
        """计算整个解的总成本"""
        total_dist = 0
        total_penalty = 0
        
        for route in solution:
            d, p, _, _ = self.calculate_route_cost(route)
            total_dist += d
            total_penalty += p
            
        return total_dist + total_penalty

    def generate_initial_solution(self):
        """贪婪算法生成初始解"""
        unvisited = self.customers.copy()
        random.shuffle(unvisited) # 随机打乱
        solution = []
        
        while unvisited:
            route = []
            load = 0
            curr_time = 0
            curr_node = 0
            
            while unvisited:
                # 寻找下一个可行点（这里简化为寻找最近的可行点，或者直接取下一个）
                # 为了简单起见，这里直接取列表中的下一个，如果塞得下就塞
                candidate = unvisited[0]
                demand = self.demand[candidate]
                
                # 预判容量
                if load + demand > self.capacity:
                    break
                
                # 预判时间窗 (简单检查)
                dist = self.dist_matrix[curr_node][candidate]
                arrival = max(curr_time + self.service_time.get(curr_node, 0) + dist, self.ready_time[candidate])
                
                if arrival > self.due_date[candidate]:
                    # 如果超时，尝试找列表里别的点，或者直接结束这条路径
                    break
                
                # 加入路径
                route.append(candidate)
                unvisited.pop(0)
                load += demand
                curr_time = arrival
                curr_node = candidate
                
            if not route and unvisited: 
                # 如果一个都加不进去（可能是逻辑死锁），强制加一个并接受惩罚，交给SA优化
                candidate = unvisited.pop(0)
                route.append(candidate)
                
            solution.append(route)
        
        return solution

    # ================= 邻域算子 =================
    def neighbor_relocate(self, solution):
        """随机将一个客户移动到另一个位置"""
        new_sol = copy.deepcopy(solution)
        if not new_sol: return new_sol
        
        # 随机选择源路径和客户
        r_idx = random.randrange(len(new_sol))
        if not new_sol[r_idx]: return new_sol
        c_idx = random.randrange(len(new_sol[r_idx]))
        
        customer = new_sol[r_idx].pop(c_idx)
        
        # 如果路径变空，移除路径
        if not new_sol[r_idx]:
            new_sol.pop(r_idx)
        
        # 随机选择目标路径（可以是新建路径）
        if random.random() < 0.1 or len(new_sol) == 0: # 10%概率新建路径
            new_sol.append([customer])
        else:
            target_r_idx = random.randrange(len(new_sol))
            # 插入位置
            insert_pos = random.randint(0, len(new_sol[target_r_idx]))
            new_sol[target_r_idx].insert(insert_pos, customer)
            
        return new_sol

    def neighbor_swap(self, solution):
        """随机交换两个客户"""
        new_sol = copy.deepcopy(solution)
        if len(new_sol) < 1: return new_sol
        
        # 选两个位置
        r1 = random.randrange(len(new_sol))
        r2 = random.randrange(len(new_sol))
        
        if not new_sol[r1] or not new_sol[r2]: return new_sol
        
        c1 = random.randrange(len(new_sol[r1]))
        c2 = random.randrange(len(new_sol[r2]))
        
        # 交换
        new_sol[r1][c1], new_sol[r2][c2] = new_sol[r2][c2], new_sol[r1][c1]
        
        return new_sol

    def neighbor_2opt(self, solution):
        """对某条路径进行2-opt反转"""
        new_sol = copy.deepcopy(solution)
        r_idx = random.randrange(len(new_sol))
        route = new_sol[r_idx]
        
        if(len(route) < 2): return new_sol
        
        i, j = sorted(random.sample(range(len(route)), 2))
        # 反转 i 到 j 的片段
        new_sol[r_idx] = route[:i] + route[i:j+1][::-1] + route[j+1:]
        
        return new_sol

    def solve(self):
        """执行模拟退火"""
        print("开始模拟退火求解...")
        
        # 初始化
        current_solution = self.generate_initial_solution()
        current_cost = self.calculate_total_cost(current_solution)
        
        self.best_solution = copy.deepcopy(current_solution)
        self.best_cost = current_cost
        
        T = self.T_start
        iter_count = 0
        
        # 记录收敛历史
        self.best_cost_history = [self.best_cost]
        self.current_cost_history = [current_cost]
        self.temperature_history = [T]
        
        start_time = time.time()
        
        while T > self.T_end:
            for _ in range(self.max_iter):
                # 选择算子
                op = random.random()
                if op < 0.4:
                    neighbor = self.neighbor_relocate(current_solution)
                elif op < 0.8:
                    neighbor = self.neighbor_swap(current_solution)
                else:
                    neighbor = self.neighbor_2opt(current_solution)
                
                neighbor_cost = self.calculate_total_cost(neighbor)
                
                # 计算能量差
                delta = neighbor_cost - current_cost
                
                # Metropolis准则
                if delta < 0 or random.random() < math.exp(-delta / T):
                    current_solution = neighbor
                    current_cost = neighbor_cost
                    
                    if current_cost < self.best_cost:
                        self.best_solution = copy.deepcopy(current_solution)
                        self.best_cost = current_cost
            
            # 降温
            T *= self.alpha
            iter_count += 1
            
            # 记录历史
            self.best_cost_history.append(self.best_cost)
            self.current_cost_history.append(current_cost)
            self.temperature_history.append(T)
            
            if iter_count % 100 == 0:
                print(f"Iter {iter_count}, Temp: {T:.2f}, Best Cost: {self.best_cost:.2f}")
                
        end_time = time.time()
        self.solve_runtime = end_time - start_time
        print(f"求解结束，耗时: {self.solve_runtime:.2f}秒")
        print(f"最终目标值 (包含惩罚): {self.best_cost:.2f}")
        
        self.format_solution_for_plotting()
        
    def format_solution_for_plotting(self):
        """将解转换为绘图所需的格式，并重新计算精确时间"""
        self.routes = {}
        vehicle_id = 0
        
        self.total_real_dist = 0
        self.valid_flag = True
        self.load_records = {}
        
        print("\n最终路径详情:")
        
        for route in self.best_solution:
            if not route: continue
            
            full_route = [0] + route + [0] # 加上仓库
            self.routes[vehicle_id] = [full_route] # 格式适配原plot代码: {id: [[0,1,2,0]]}
            
            # 打印详情
            dist, pen, load, _ = self.calculate_route_cost(route)
            self.total_real_dist += dist
            self.load_records[vehicle_id] = load
            
            print(f"车辆 {vehicle_id + 1}: {' -> '.join(map(str, full_route))}")
            print(f"  距离: {dist:.2f}, 载重: {load}/{self.capacity}")
            
            # 计算详细时间
            curr_time = 0
            prev = 0
            is_route_valid = True
            time_str = []
            
            for node in route:
                travel = self.dist_matrix[prev][node]
                arrival = curr_time + self.service_time.get(prev, 0) + travel
                start = max(arrival, self.ready_time[node])
                
                self.time_records[(node, vehicle_id)] = start # 记录以便核对
                
                if start > self.due_date[node]:
                    time_str.append(f"{node}(迟到!)")
                    is_route_valid = False
                else:
                    time_str.append(f"{node}(OK)")
                
                curr_time = start
                prev = node
            
            # 回仓库
            arrival_depot = curr_time + self.service_time[prev] + self.dist_matrix[prev][0]
            if arrival_depot > self.due_date[0]:
                print(f"  回仓库超时! 到达:{arrival_depot:.1f}, 截止:{self.due_date[0]}")
                is_route_valid = False
            
            if load > self.capacity:
                print(f"  !! 超载 !!")
                is_route_valid = False
            
            if not is_route_valid:
                self.valid_flag = False
            
            vehicle_id += 1
            
        print(f"\n总行驶距离: {self.total_real_dist:.2f}")
        print(f"解的可行性: {'可行' if self.valid_flag else '不可行 (存在违反约束)'}")

    def print_solution(self, save_to_file=True):
        """打印解决方案，并可选保存到文件"""
        if not hasattr(self, 'routes'):
            print("尚未求解或提取解")
            return
        
        # 创建SA-solution文件夹如果不存在
        if save_to_file and not os.path.exists('VRPTW-SA-solution'):
            os.makedirs('VRPTW-SA-solution')
        
        output_lines = []
        
        # 输出目标值
        status_msg = f"最终目标值 (包含惩罚): {self.best_cost:.2f}"
        print(status_msg)
        output_lines.append(status_msg)
        
        feasibility_msg = f"解的可行性: {'可行' if self.valid_flag else '不可行 (存在违反约束)'}"
        print(feasibility_msg)
        output_lines.append(feasibility_msg)
        
        header = "\n车辆路径详情:"
        print(header)
        output_lines.append(header)
        
        total_demand = sum(self.load_records.values())
        
        for k, routes_list in self.routes.items():
            vehicle_header = f"\n车辆 {k+1}:"
            print(vehicle_header)
            output_lines.append(vehicle_header)
            
            for route_idx, route in enumerate(routes_list):
                # 计算路径距离（去掉首尾仓库后）
                route_without_depot = route[1:-1]  # 去掉首尾的0
                route_distance = 0
                
                for i in range(len(route)-1):
                    route_distance += self.dist_matrix[route[i]][route[i+1]]
                
                route_line = f"  路径 {route_idx+1}: {' -> '.join(map(str, route))}"
                print(route_line)
                output_lines.append(route_line)
                
                distance_line = f"    距离: {route_distance:.2f}"
                print(distance_line)
                output_lines.append(distance_line)
                
                load = self.load_records.get(k, 0)
                demand_line = f"    载重: {load}/{self.capacity}"
                print(demand_line)
                output_lines.append(demand_line)
                
                # 时间窗检查
                time_header = f"    时间窗满足情况:"
                print(time_header)
                output_lines.append(time_header)
                
                curr_time = 0
                prev = 0
                for node in route_without_depot:
                    travel = self.dist_matrix[prev][node]
                    arrival = curr_time + self.service_time.get(prev, 0) + travel
                    start = max(arrival, self.ready_time[node])
                    ready = self.ready_time.get(node, 0)
                    due = self.due_date.get(node, 1236)
                    
                    time_line = f"      客户 {node}: 到达时间 {start:.2f}, 时间窗 [{ready}, {due}]"
                    print(time_line)
                    output_lines.append(time_line)
                    
                    curr_time = start
                    prev = node
        
        summary_line1 = f"\n总行驶距离: {self.total_real_dist:.2f}"
        print(summary_line1)
        output_lines.append(summary_line1)
        
        summary_line2 = f"总配送量: {total_demand}"
        print(summary_line2)
        output_lines.append(summary_line2)
        
        # 统计使用车辆数
        used_vehicles = len(self.routes)
        summary_line3 = f"使用车辆数: {used_vehicles}/{self.num_vehicles}"
        print(summary_line3)
        output_lines.append(summary_line3)
        
        # 求解时间统计
        if hasattr(self, 'solve_runtime'):
            runtime_line = f"求解时间: {self.solve_runtime:.2f} 秒"
            print(runtime_line)
            output_lines.append(runtime_line)
        
        # 保存到文件
        if save_to_file:
            name = self.dataset_name or 'solution'
            output_path = f"VRPTW-SA-solution/{name}_solution.txt"
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(output_lines))
            print(f"\n运行结果已保存到: {output_path}")
    
    def plot_solution(self, save_path=None):
        """绘制解决方案图并保存"""
        if not self.routes:
            print("没有可绘制的路径")
            return
        
        # 创建VRPTW-SA-solution文件夹如果不存在
        if not os.path.exists('VRPTW-SA-solution'):
            os.makedirs('VRPTW-SA-solution')
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        colors = cm.tab20(np.linspace(0, 1, len(self.routes)))
        
        # 子图1：客户分布
        ax1.set_title('客户点分布')
        depot_x, depot_y = self.coordinates[0]
        ax1.scatter(depot_x, depot_y, c='red', s=200, marker='s', label='仓库', edgecolors='black', zorder=5)
        
        customer_x = [self.coordinates[i][0] for i in self.customers]
        customer_y = [self.coordinates[i][1] for i in self.customers]
        customer_demand = [self.demand[i] for i in self.customers]
        
        scatter = ax1.scatter(customer_x, customer_y, c=customer_demand, 
                            cmap='viridis', s=100, alpha=0.7, edgecolors='black', zorder=4)
        plt.colorbar(scatter, ax=ax1, label='需求量')
        
        for i in self.customers:
            ax1.text(self.coordinates[i][0], self.coordinates[i][1], str(i), fontsize=8, ha='center', va='center', zorder=6)
        
        ax1.set_xlabel('X坐标')
        ax1.set_ylabel('Y坐标')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # 子图2：路径
        ax2.set_title(f'SA优化结果 (Cost: {self.best_cost:.2f})')
        ax2.scatter(depot_x, depot_y, c='red', s=200, marker='s', label='仓库', edgecolors='black', zorder=5)
        ax2.scatter(customer_x, customer_y, c='gray', s=50, alpha=0.5, edgecolors='black', zorder=4)
        
        for k, routes_list in self.routes.items():
            color = colors[k % len(colors)]
            for route in routes_list:
                route_x = [self.coordinates[node][0] for node in route]
                route_y = [self.coordinates[node][1] for node in route]
                
                ax2.plot(route_x, route_y, color=color, linewidth=2, alpha=0.8, label=f'车{k+1}')
                ax2.scatter(route_x, route_y, color=color, s=80, edgecolors='black', zorder=5)
                
                # 箭头
                for i in range(len(route)-1):
                    start_x, start_y = self.coordinates[route[i]]
                    end_x, end_y = self.coordinates[route[i+1]]
                    ax2.annotate('', xy=(end_x, end_y), xytext=(start_x, start_y),
                                arrowprops=dict(arrowstyle='->', color=color, lw=1.5, alpha=0.7))
        
        ax2.set_xlabel('X坐标')
        ax2.set_ylabel('Y坐标')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        target_path = save_path
        if target_path is None:
            name = self.dataset_name or 'solution'
            target_path = f"VRPTW-SA-solution/{name}_cvprtw_solution.png"
        plt.savefig(target_path, dpi=300, bbox_inches='tight')
        print(f"\n图形已保存到: {target_path}")
        
        plt.show()
    
    def plot_convergence(self, save_path=None):
        """绘制收敛曲线图"""
        if not hasattr(self, 'best_cost_history'):
            print("尚未求解或无收敛历史记录")
            return
        
        # 创建VRPTW-SA-solution文件夹如果不存在
        if not os.path.exists('VRPTW-SA-solution'):
            os.makedirs('VRPTW-SA-solution')
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. 最优值收敛曲线
        ax1 = axes[0, 0]
        ax1.plot(self.best_cost_history, 'b-', linewidth=2, label='最优值')
        ax1.set_xlabel('迭代次数')
        ax1.set_ylabel('目标函数值')
        ax1.set_title('最优值收敛曲线')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # 2. 当前值收敛曲线
        ax2 = axes[0, 1]
        ax2.plot(self.current_cost_history, 'r-', linewidth=2, label='当前值', alpha=0.7)
        ax2.plot(self.best_cost_history, 'b-', linewidth=2, label='最优值')
        ax2.set_xlabel('迭代次数')
        ax2.set_ylabel('目标函数值')
        ax2.set_title('当前值与最优值对比')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # 3. 温度变化曲线
        ax3 = axes[1, 0]
        ax3.semilogy(self.temperature_history, 'g-', linewidth=2)
        ax3.set_xlabel('迭代次数')
        ax3.set_ylabel('温度 (对数)')
        ax3.set_title('温度冷却曲线')
        ax3.grid(True, alpha=0.3)
        
        # 4. 改进次数统计
        ax4 = axes[1, 1]
        improvements = []
        for i in range(1, len(self.best_cost_history)):
            if self.best_cost_history[i] < self.best_cost_history[i-1]:
                improvements.append(i)
        
        if improvements:
            ax4.scatter(improvements, [self.best_cost_history[i] for i in improvements], 
                       c='blue', s=50, alpha=0.6, label='发生改进的位置')
            ax4.plot(self.best_cost_history, 'b-', linewidth=1.5, alpha=0.4)
        else:
            ax4.plot(self.best_cost_history, 'b-', linewidth=2)
        
        ax4.set_xlabel('迭代次数')
        ax4.set_ylabel('目标函数值')
        ax4.set_title(f'解的改进情况 (共 {len(improvements)} 次改进)')
        ax4.grid(True, alpha=0.3)
        if improvements:
            ax4.legend()
        
        plt.tight_layout()
        
        target_path = save_path
        if target_path is None:
            name = self.dataset_name or 'solution'
            target_path = f"VRPTW-SA-solution/{name}_convergence.png"
        plt.savefig(target_path, dpi=300, bbox_inches='tight')
        print(f"\n收敛曲线已保存到: {target_path}")
        
        plt.show()

# ================= 2. 主程序 =================
if __name__ == "__main__":
    # 初始化模型
    sa_model = CVRPTW_SimulatedAnnealing(data_file='Solomon/c101.txt')
    
    # 求解
    sa_model.solve()
    
    # 保存结果
    sa_model.print_solution(save_to_file=True)
    
    # 绘制路径图
    sa_model.plot_solution()
    
    # 绘制收敛曲线
    sa_model.plot_convergence()