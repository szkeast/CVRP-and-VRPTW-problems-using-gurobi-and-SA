import os
import math
import random
import copy
import time
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# 设置字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial']
plt.rcParams['mathtext.fontset'] = 'dejavusans'
plt.rcParams['axes.unicode_minus'] = False  # 禁用 Unicode 减号
plt.rcParams['font.family'] = 'sans-serif'  # 设置字体族
matplotlib.rcParams['pdf.fonttype'] = 42    # 确保文字能正确显示

# ================= 1. CVRP 模拟退火算法类 =================

class CVRP_SimulatedAnnealing:
    def __init__(self, data_file):
        self.data_file = data_file
        self.dataset_name = os.path.splitext(os.path.basename(data_file))[0]
        self.read_data(data_file)
        
        # SA参数
        self.T_start = 2000     # 初始温度
        self.T_end = 0.1        # 终止温度
        self.alpha = 0.99       # 降温系数
        self.max_iter = 1000    # 每个温度下的迭代次数
        self.penalty_capacity = 1000  # 容量惩罚权重
        
        # 结果存储
        self.best_solution = []
        self.best_cost = float('inf')
        self.routes = {}         # 用于绘图的字典格式

    def read_data(self, file_path):
        """读取数据文件 (忽略时间窗列)"""
        self.dataset_name = os.path.splitext(os.path.basename(file_path))[0]
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        # 初始化数据容器
        self.coordinates = {}
        self.demand = {}
        # 注意：此处移除了 ready_time, due_date, service_time 的初始化
        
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
            # 即使是 Solomon 格式，我们只取前4列：id, x, y, demand
            if len(parts) >= 4:
                try:
                    cust_id = int(parts[0])
                    x = float(parts[1])
                    y = float(parts[2])
                    demand_val = float(parts[3])
                    
                    self.coordinates[cust_id] = (x, y)
                    self.demand[cust_id] = demand_val
                except:
                    continue
        
        if not self.coordinates:
            raise ValueError(f"未能从文件 {file_path} 解析到客户数据")
        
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
        
        print(f"成功读取数据 (CVRP模式): {self.num_customers}个客户, {self.num_vehicles}辆车, 容量={self.capacity}")

    def calculate_route_cost(self, route):
        """计算单条路径的成本：距离 + 容量惩罚"""
        dist = 0
        load = 0
        penalty = 0
        
        # 从仓库出发
        prev_node = 0
        
        for node in route:
            # 距离
            dist += self.dist_matrix[prev_node][node]
            # 载重
            load += self.demand[node]
            
            prev_node = node
        
        # 返回仓库
        dist += self.dist_matrix[prev_node][0]
        
        # 容量惩罚
        if load > self.capacity:
            penalty += (load - self.capacity) * self.penalty_capacity
            
        return dist, penalty, load

    def calculate_total_cost(self, solution):
        """计算整个解的总成本"""
        total_dist = 0
        total_penalty = 0
        
        for route in solution:
            d, p, _ = self.calculate_route_cost(route)
            total_dist += d
            total_penalty += p
            
        return total_dist + total_penalty

    def generate_initial_solution(self):
        """贪婪算法生成初始解 (不考虑时间窗)"""
        unvisited = self.customers.copy()
        random.shuffle(unvisited) # 随机打乱
        solution = []
        
        while unvisited:
            route = []
            load = 0
            curr_node = 0
            
            while unvisited:
                # 寻找下一个可行点
                candidate = unvisited[0]
                demand = self.demand[candidate]
                
                # 预判容量
                if load + demand > self.capacity:
                    break
                
                # 加入路径 (CVRP不检查时间)
                route.append(candidate)
                unvisited.pop(0)
                load += demand
                curr_node = candidate
                
            if not route and unvisited: 
                # 强制加一个防止死循环（虽然CVRP很难死锁，除非单个点需求 > 容量）
                candidate = unvisited.pop(0)
                route.append(candidate)
                
            solution.append(route)
        
        return solution

    # ================= 邻域算子 (保持不变) =================
    def neighbor_relocate(self, solution):
        """随机将一个客户移动到另一个位置"""
        new_sol = copy.deepcopy(solution)
        if not new_sol: return new_sol
        
        r_idx = random.randrange(len(new_sol))
        if not new_sol[r_idx]: return new_sol
        c_idx = random.randrange(len(new_sol[r_idx]))
        
        customer = new_sol[r_idx].pop(c_idx)
        
        if not new_sol[r_idx]:
            new_sol.pop(r_idx)
        
        if random.random() < 0.1 or len(new_sol) == 0: 
            new_sol.append([customer])
        else:
            target_r_idx = random.randrange(len(new_sol))
            insert_pos = random.randint(0, len(new_sol[target_r_idx]))
            new_sol[target_r_idx].insert(insert_pos, customer)
            
        return new_sol

    def neighbor_swap(self, solution):
        """随机交换两个客户"""
        new_sol = copy.deepcopy(solution)
        if len(new_sol) < 1: return new_sol
        
        r1 = random.randrange(len(new_sol))
        r2 = random.randrange(len(new_sol))
        
        if not new_sol[r1] or not new_sol[r2]: return new_sol
        
        c1 = random.randrange(len(new_sol[r1]))
        c2 = random.randrange(len(new_sol[r2]))
        
        new_sol[r1][c1], new_sol[r2][c2] = new_sol[r2][c2], new_sol[r1][c1]
        
        return new_sol

    def neighbor_2opt(self, solution):
        """对某条路径进行2-opt反转"""
        new_sol = copy.deepcopy(solution)
        r_idx = random.randrange(len(new_sol))
        route = new_sol[r_idx]
        
        if(len(route) < 2): return new_sol
        
        i, j = sorted(random.sample(range(len(route)), 2))
        new_sol[r_idx] = route[:i] + route[i:j+1][::-1] + route[j+1:]
        
        return new_sol

    def solve(self):
        """执行模拟退火"""
        print("开始 CVRP 模拟退火求解...")
        
        current_solution = self.generate_initial_solution()
        current_cost = self.calculate_total_cost(current_solution)
        
        self.best_solution = copy.deepcopy(current_solution)
        self.best_cost = current_cost
        
        T = self.T_start
        iter_count = 0
        
        self.best_cost_history = [self.best_cost]
        self.current_cost_history = [current_cost]
        self.temperature_history = [T]
        
        start_time = time.time()
        
        while T > self.T_end:
            for _ in range(self.max_iter):
                op = random.random()
                if op < 0.4:
                    neighbor = self.neighbor_relocate(current_solution)
                elif op < 0.8:
                    neighbor = self.neighbor_swap(current_solution)
                else:
                    neighbor = self.neighbor_2opt(current_solution)
                
                neighbor_cost = self.calculate_total_cost(neighbor)
                
                delta = neighbor_cost - current_cost
                
                if delta < 0 or random.random() < math.exp(-delta / T):
                    current_solution = neighbor
                    current_cost = neighbor_cost
                    
                    if current_cost < self.best_cost:
                        self.best_solution = copy.deepcopy(current_solution)
                        self.best_cost = current_cost
            
            T *= self.alpha
            iter_count += 1
            
            self.best_cost_history.append(self.best_cost)
            self.current_cost_history.append(current_cost)
            self.temperature_history.append(T)
            
            if iter_count % 100 == 0:
                print(f"Iter {iter_count}, Temp: {T:.2f}, Best Cost: {self.best_cost:.2f}")
                
        end_time = time.time()
        self.solve_runtime = end_time - start_time
        print(f"求解结束，耗时: {self.solve_runtime:.2f}秒")
        print(f"最终目标值: {self.best_cost:.2f}")
        
        self.format_solution_for_plotting()
        
    def format_solution_for_plotting(self):
        """提取绘图所需数据"""
        self.routes = {}
        vehicle_id = 0
        
        self.total_real_dist = 0
        self.valid_flag = True
        self.load_records = {}
        
        print("\n最终路径详情:")
        
        for route in self.best_solution:
            if not route: continue
            
            full_route = [0] + route + [0] 
            self.routes[vehicle_id] = [full_route] 
            
            # 打印详情 (无时间窗信息)
            dist, pen, load = self.calculate_route_cost(route)
            self.total_real_dist += dist
            self.load_records[vehicle_id] = load
            
            print(f"车辆 {vehicle_id + 1}: {' -> '.join(map(str, full_route))}")
            print(f"  距离: {dist:.2f}, 载重: {load}/{self.capacity}")
            
            if load > self.capacity:
                print(f"  !! 超载 !!")
                self.valid_flag = False
            
            vehicle_id += 1
            
        print(f"\n总行驶距离: {self.total_real_dist:.2f}")
        print(f"解的可行性: {'可行' if self.valid_flag else '不可行 (存在容量违约)'}")

    def print_solution(self, save_to_file=True):
        """打印解决方案"""
        if not hasattr(self, 'routes'):
            print("尚未求解或提取解")
            return
        
        # 更改保存文件夹名称
        if save_to_file and not os.path.exists('CVRP-SA-solution'):
            os.makedirs('CVRP-SA-solution')
        
        output_lines = []
        
        status_msg = f"最终目标值: {self.best_cost:.2f}"
        print(status_msg)
        output_lines.append(status_msg)
        
        feasibility_msg = f"解的可行性: {'可行' if self.valid_flag else '不可行 (存在容量违约)'}"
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
                route_distance = 0
                for i in range(len(route)-1):
                    route_distance += self.dist_matrix[route[i]][route[i+1]]
                
                route_line = f"  路径: {' -> '.join(map(str, route))}"
                print(route_line)
                output_lines.append(route_line)
                
                distance_line = f"    距离: {route_distance:.2f}"
                print(distance_line)
                output_lines.append(distance_line)
                
                load = self.load_records.get(k, 0)
                demand_line = f"    载重: {load}/{self.capacity}"
                print(demand_line)
                output_lines.append(demand_line)
        
        summary_line1 = f"\n总行驶距离: {self.total_real_dist:.2f}"
        print(summary_line1)
        output_lines.append(summary_line1)
        
        summary_line2 = f"总配送量: {total_demand}"
        print(summary_line2)
        output_lines.append(summary_line2)
        
        used_vehicles = len(self.routes)
        summary_line3 = f"使用车辆数: {used_vehicles}/{self.num_vehicles}"
        print(summary_line3)
        output_lines.append(summary_line3)
        
        # 求解时间统计
        if hasattr(self, 'solve_runtime'):
            runtime_line = f"求解时间: {self.solve_runtime:.2f} 秒"
            print(runtime_line)
            output_lines.append(runtime_line)
        
        if save_to_file:
            name = self.dataset_name or 'solution'
            output_path = f"CVRP-SA-solution/{name}_solution.txt"
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(output_lines))
            print(f"\n运行结果已保存到: {output_path}")
    
    def plot_solution(self, save_path=None):
        """绘制解决方案图"""
        if not self.routes:
            print("没有可绘制的路径")
            return
        
        if not os.path.exists('CVRP-SA-solution'):
            os.makedirs('CVRP-SA-solution')
        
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
            target_path = f"CVRP-SA-solution/{name}_cvrp_solution.png"
        plt.savefig(target_path, dpi=300, bbox_inches='tight')
        print(f"\n图形已保存到: {target_path}")
        
        plt.show()
    
    def plot_convergence(self, save_path=None):
        """绘制收敛曲线图"""
        if not hasattr(self, 'best_cost_history'):
            print("尚未求解或无收敛历史记录")
            return
        
        if not os.path.exists('CVRP-SA-solution'):
            os.makedirs('CVRP-SA-solution')
        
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
            target_path = f"CVRP-SA-solution/{name}_convergence.png"
        plt.savefig(target_path, dpi=300, bbox_inches='tight')
        print(f"\n收敛曲线已保存到: {target_path}")
        
        plt.show()

# ================= 2. 主程序 =================
if __name__ == "__main__":
    # 初始化模型 - 依然可以使用 C101 等文件，但会自动忽略时间数据
    sa_model = CVRP_SimulatedAnnealing(data_file='Solomon/rc101.txt')
    
    # 求解
    sa_model.solve()
    
    # 保存结果
    sa_model.print_solution(save_to_file=True)
    
    # 绘制路径图
    sa_model.plot_solution()
    
    # 绘制收敛曲线
    sa_model.plot_convergence()