import os
import gurobipy as gp
from gurobipy import GRB
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# 设置字体以支持中文，避免 matplotlib 发出缺字警告
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class CVRPTWModel:
    def __init__(self, data_file=None):
        self.dataset_name = None
        if data_file:
            self.read_data(data_file)
        else:
            self.num_customers = 10
            self.num_vehicles = 3
            self.capacity = 100
            self.generate_random_data()
    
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
        reading_customers = False
        customer_id = 0
        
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
                    
                    customer_id = cust_id
                except:
                    continue
        
        if not self.coordinates:
            raise ValueError(f"未能从文件 {file_path} 解析到客户数据，请检查文件格式或分隔符")
        # 设置客户数量
        self.num_customers = max(self.coordinates.keys())
        
        # 创建节点列表
        self.D = [0]  # 仓库（起点和终点相同）
        self.C = list(range(1, self.num_customers + 1))  # 客户
        self.nodes = self.D + self.C
        self.K = list(range(self.num_vehicles))
        
        # 计算距离矩阵（欧几里得距离）
        self.calculate_distance_matrix()
        
        print(f"成功读取数据: {self.num_customers}个客户, {self.num_vehicles}辆车, 容量={self.capacity}")
    
    def calculate_distance_matrix(self):
        """计算节点间的距离矩阵"""
        n = len(self.nodes)
        self.T = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    x1, y1 = self.coordinates.get(self.nodes[i], (0, 0))
                    x2, y2 = self.coordinates.get(self.nodes[j], (0, 0))
                    self.T[i][j] = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    
    def generate_random_data(self):
        """生成随机数据（当没有提供数据文件时使用）"""
        self.dataset_name = 'random'
        np.random.seed(42)
        
        # 生成随机坐标
        self.coordinates = {}
        for i in range(self.num_customers + 1):
            self.coordinates[i] = (np.random.rand() * 100, np.random.rand() * 100)
        
        # 生成随机需求
        self.demand = {i: np.random.randint(5, 30) for i in self.C}
        
        # 生成随机时间窗
        self.ready_time = {i: np.random.randint(0, 200) for i in self.C}
        self.due_date = {i: self.ready_time[i] + np.random.randint(100, 300) for i in self.C}
        self.service_time = {i: np.random.randint(10, 30) for i in self.C}
        
        # 创建节点列表
        self.D = [0]
        self.C = list(range(1, self.num_customers + 1))
        self.nodes = self.D + self.C
        self.K = list(range(self.num_vehicles))
        
        # 计算距离矩阵
        self.calculate_distance_matrix()
    
    def build_model(self):
        """构建带时间窗的CVRP模型"""
        self.model = gp.Model("CVRPTW")
        
        # 创建决策变量
        self.x = {}
        for i in self.nodes:
            for j in self.nodes:
                for k in self.K:
                    if i != j:
                        self.x[i, j, k] = self.model.addVar(
                            vtype=GRB.BINARY,
                            name=f"x_{i}_{j}_{k}"
                        )
        
        # 时间变量（到达每个节点的时间）
        self.time = {}
        for i in self.nodes:
            for k in self.K:
                self.time[i, k] = self.model.addVar(
                    vtype=GRB.CONTINUOUS,
                    lb=self.ready_time.get(i, 0),
                    ub=self.due_date.get(i, 1236),
                    name=f"time_{i}_{k}"
                )
        
        # 目标函数：最小化总旅行时间
        self.model.setObjective(
            gp.quicksum(self.T[i][j] * self.x[i, j, k]
                       for i in self.nodes
                       for j in self.nodes
                       for k in self.K
                       if i != j),
            GRB.MINIMIZE
        )
        
        # 约束1：每个客户必须被恰好一辆车访问
        for i in self.C:
            self.model.addConstr(
                gp.quicksum(self.x[i, j, k]
                           for j in self.nodes
                           for k in self.K
                           if i != j) == 1,
                name=f"visit_{i}"
            )
        
        # 约束2：流量守恒
        for k in self.K:
            for j in self.nodes:
                in_flow = gp.quicksum(self.x[i, j, k] 
                                     for i in self.nodes if i != j)
                out_flow = gp.quicksum(self.x[j, i, k] 
                                      for i in self.nodes if i != j)
                self.model.addConstr(in_flow == out_flow, 
                                   name=f"flow_{j}_{k}")
        
        # 约束3：每辆车从仓库出发并返回仓库
        for k in self.K:
            # 从仓库出发
            self.model.addConstr(
                gp.quicksum(self.x[self.D[0], j, k] 
                           for j in self.C) <= 1,
                name=f"start_{k}"
            )
            # 返回仓库
            self.model.addConstr(
                gp.quicksum(self.x[i, self.D[0], k] 
                           for i in self.C) <= 1,
                name=f"end_{k}"
            )
        
        # 约束4：容量约束
        for k in self.K:
            self.model.addConstr(
                gp.quicksum(self.demand[i] * 
                           gp.quicksum(self.x[i, j, k] 
                                     for j in self.nodes if i != j)
                           for i in self.C) <= self.capacity,
                name=f"capacity_{k}"
            )
        
        # 约束5：时间窗约束
        M = 10000  # 大M
        for i in self.nodes:
            for j in self.nodes:
                if i != j and i != 0:  # 排除从仓库出发的约束
                    for k in self.K:
                        if (i, j, k) in self.x:
                            self.model.addConstr(
                                self.time[j, k] >= self.time[i, k] + 
                                self.service_time.get(i, 0) + 
                                self.T[i][j] - M * (1 - self.x[i, j, k]),
                                name=f"time_{i}_{j}_{k}"
                            )
        
        # 约束6：消除子回路（MTZ方法）
        u = {}
        for i in self.nodes:
            u[i] = self.model.addVar(vtype=GRB.CONTINUOUS, 
                                    lb=0, 
                                    ub=len(self.nodes)-1,
                                    name=f"u_{i}")
        
        for i in self.C:
            for j in self.C:
                if i != j:
                    for k in self.K:
                        if (i, j, k) in self.x:
                            self.model.addConstr(
                                u[i] - u[j] + len(self.nodes) * self.x[i, j, k] 
                                <= len(self.nodes) - 1,
                                name=f"subtour_{i}_{j}_{k}"
                            )
        
        # 设置求解参数
        self.model.setParam('TimeLimit', 3600*4)  # 4小时时间限制
        self.model.setParam('MIPGap', 0.05)   # 5%的MIP间隙
        self.model.setParam('Threads', 4)     # 使用4个线程
    
    def solve(self):
        """求解模型"""
        self.model.optimize()
        return self.model.status
    
    def extract_solution(self):
        """从解中提取路径信息"""
        # 若没有可用解，直接返回 False，避免访问 .X 属性报错
        if self.model is None:
            print("模型尚未构建或求解")
            return False

        if self.model.status == GRB.OPTIMAL or self.model.status == GRB.TIME_LIMIT:
            if getattr(self.model, 'SolCount', 0) < 1:
                print("求解器未返回任何解（SolCount=0）")
                return False
            self.routes = {}
            self.route_details = {}
            
            for k in self.K:
                # 找到路径起点
                start_nodes = []
                for j in self.C:
                    if (0, j, k) in self.x:
                        var = self.x[0, j, k]
                        try:
                            if var.X > 0.5:
                                start_nodes.append(j)
                        except AttributeError:
                            # 在没有解或未赋值时，避免访问 .X
                            continue
                
                if not start_nodes:
                    continue
                
                # 为每辆车找到所有路径
                vehicle_routes = []
                for start in start_nodes:
                    route = [0, start]  # 从仓库开始
                    current = start
                    visited = set([0, start])
                    
                    while True:
                        next_node = None
                        for j in self.nodes:
                            if (current != j and 
                                (current, j, k) in self.x and
                                j not in visited):
                                var = self.x[current, j, k]
                                try:
                                    if var.X > 0.5:
                                        next_node = j
                                        break
                                except AttributeError:
                                    continue
                        
                        if next_node is None:
                            # 返回仓库
                            if (current, 0, k) in self.x:
                                var = self.x[current, 0, k]
                                try:
                                    if var.X > 0.5:
                                        route.append(0)
                                except AttributeError:
                                    pass
                            break
                        
                        route.append(next_node)
                        visited.add(next_node)
                        current = next_node
                    
                    if len(route) > 2:  # 至少包含仓库和客户
                        vehicle_routes.append(route)
                
                if vehicle_routes:
                    self.routes[k] = vehicle_routes
            
            return True
        else:
            # 对不可行或未找到解的情况给出提示
            status_map = {
                GRB.INFEASIBLE: "模型不可行（INFEASIBLE）",
                GRB.UNBOUNDED: "模型无界（UNBOUNDED）",
                GRB.INF_OR_UNBD: "不可行或无界（INF_OR_UNBD）",
            }
            msg = status_map.get(self.model.status, f"未找到可行解，状态码: {self.model.status}")
            print(msg)
        return False
    
    def print_solution(self, save_to_file=True):
        """打印解决方案，并可选保存到文件"""
        if not hasattr(self, 'routes'):
            self.extract_solution()
        
        # 创建Solution文件夹如果不存在
        if save_to_file and not os.path.exists('VRPTW-Solution'):
            os.makedirs('VRPTW-Solution')
        
        # 打开文件用于写入
        output_lines = []
        
        if self.model.status == GRB.OPTIMAL:
            status_msg = f"最优目标值: {self.model.objVal:.2f}"
            print(status_msg)
            output_lines.append(status_msg)
        elif self.model.status == GRB.TIME_LIMIT:
            status_msg = f"时间限制到达，当前目标值: {self.model.objVal:.2f}"
            print(status_msg)
            output_lines.append(status_msg)
        else:
            error_msg = "未找到可行解，跳过路径与统计输出。"
            print(error_msg)
            output_lines.append(error_msg)
            if save_to_file:
                name = self.dataset_name or 'solution'
                output_path = f"VRPTW-Solution/{name}_solution.txt"
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write('\n'.join(output_lines))
            return
        
        header = "\n车辆路径详情:"
        print(header)
        output_lines.append(header)
        
        total_distance = 0
        total_demand = 0
        
        for k, vehicle_routes in self.routes.items():
            vehicle_header = f"\n车辆 {k+1}:"
            print(vehicle_header)
            output_lines.append(vehicle_header)
            
            for route_idx, route in enumerate(vehicle_routes):
                # 计算路径距离
                route_distance = 0
                route_demand = 0
                for i in range(len(route)-1):
                    route_distance += self.T[route[i]][route[i+1]]
                    if route[i] != 0:
                        route_demand += self.demand.get(route[i], 0)
                
                route_line = f"  路径 {route_idx+1}: {' -> '.join(map(str, route))}"
                print(route_line)
                output_lines.append(route_line)
                
                distance_line = f"    距离: {route_distance:.2f}"
                print(distance_line)
                output_lines.append(distance_line)
                
                demand_line = f"    载重: {route_demand}"
                print(demand_line)
                output_lines.append(demand_line)
                
                time_header = f"    时间窗满足情况:"
                print(time_header)
                output_lines.append(time_header)
                
                for node in route:
                    if node != 0 and (node, k) in self.time:
                        arrival = self.time[node, k].X
                        ready = self.ready_time.get(node, 0)
                        due = self.due_date.get(node, 1236)
                        time_line = f"      客户 {node}: 到达时间 {arrival:.2f}, 时间窗 [{ready}, {due}]"
                        print(time_line)
                        output_lines.append(time_line)
                
                total_distance += route_distance
                total_demand += route_demand
        
        summary_line1 = f"\n总行驶距离: {total_distance:.2f}"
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

        # 求解时间与误差（MIP Gap）统计
        runtime = getattr(self.model, "Runtime", None)
        gap = getattr(self.model, "MIPGap", None)

        if runtime is not None:
            runtime_line = f"求解时间: {runtime:.2f} 秒"
            print(runtime_line)
            output_lines.append(runtime_line)

        if gap is not None:
            gap_line = f"求解相对误差(MIP Gap): {gap:.4f}"
            print(gap_line)
            output_lines.append(gap_line)
        
        # 保存到文件
        if save_to_file:
            name = self.dataset_name or 'solution'
            output_path = f"VRPTW-Solution/{name}_solution.txt"
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(output_lines))
            print(f"\n运行结果已保存到: {output_path}")
    
    def plot_solution(self, save_path=None):
        """绘制解决方案图"""
        if not hasattr(self, 'routes'):
            self.extract_solution()
        
        if not self.routes:
            print("没有可绘制的路径")
            return
        
        # 创建Solution文件夹如果不存在
        if not os.path.exists('VRPTW-Solution'):
            os.makedirs('VRPTW-Solution')
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # 颜色映射
        colors = cm.tab20(np.linspace(0, 1, len(self.routes)))
        
        # 子图1：所有点的坐标图
        ax1.set_title('客户点分布')
        
        # 绘制仓库
        depot_x, depot_y = self.coordinates[0]
        ax1.scatter(depot_x, depot_y, c='red', s=200, marker='s', label='仓库', edgecolors='black', zorder=5)
        
        # 绘制客户点
        customer_x = [self.coordinates[i][0] for i in self.C]
        customer_y = [self.coordinates[i][1] for i in self.C]
        customer_demand = [self.demand[i] for i in self.C]
        
        scatter = ax1.scatter(customer_x, customer_y, c=customer_demand, 
                            cmap='viridis', s=100, alpha=0.7, edgecolors='black', zorder=4)
        
        # 添加颜色条
        cbar = plt.colorbar(scatter, ax=ax1)
        cbar.set_label('需求量')
        
        # 添加客户编号
        for i in self.C:
            x, y = self.coordinates[i]
            ax1.text(x, y, str(i), fontsize=8, ha='center', va='center', zorder=6)
        
        ax1.set_xlabel('X坐标')
        ax1.set_ylabel('Y坐标')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # 子图2：车辆路线图
        ax2.set_title('车辆路径图')
        
        # 绘制仓库
        ax2.scatter(depot_x, depot_y, c='red', s=200, marker='s', label='仓库', edgecolors='black', zorder=5)
        
        # 绘制客户点
        ax2.scatter(customer_x, customer_y, c='gray', s=50, alpha=0.5, edgecolors='black', zorder=4)
        
        # 绘制每辆车的路径
        for k, vehicle_routes in self.routes.items():
            color = colors[k % len(colors)]
            
            for route in vehicle_routes:
                # 提取路径上的坐标
                route_x = [self.coordinates[node][0] for node in route]
                route_y = [self.coordinates[node][1] for node in route]
                
                # 绘制路径线
                ax2.plot(route_x, route_y, color=color, linewidth=2, alpha=0.8, 
                        label=f'车辆 {k+1}' if route == vehicle_routes[0] else "")
                
                # 绘制路径点
                ax2.scatter(route_x, route_y, color=color, s=80, edgecolors='black', zorder=5)
                
                # 添加方向箭头
                for i in range(len(route)-1):
                    start_x, start_y = self.coordinates[route[i]]
                    end_x, end_y = self.coordinates[route[i+1]]
                    
                    # 计算箭头位置（在路径的中间）
                    mid_x = start_x + (end_x - start_x) * 0.5
                    mid_y = start_y + (end_y - start_y) * 0.5
                    
                    # 绘制箭头
                    ax2.annotate('', xy=(end_x, end_y), xytext=(start_x, start_y),
                                arrowprops=dict(arrowstyle='->', color=color, lw=1.5, alpha=0.7))
        
        ax2.set_xlabel('X坐标')
        ax2.set_ylabel('Y坐标')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        plt.tight_layout()
        
        target_path = save_path
        if target_path is None:
            name = self.dataset_name or 'solution'
            target_path = f"VRPTW-Solution/{name}_cvprtw_solution.png"
        plt.savefig(target_path, dpi=300, bbox_inches='tight')
        print(f"图形已保存到: {target_path}")
        
        plt.show()

# 使用示例
if __name__ == "__main__":
    cvrptw = CVRPTWModel(data_file='Solomon/rc102.txt')
    cvrptw.build_model()
    status = cvrptw.solve()
    
    if status == GRB.OPTIMAL or status == GRB.TIME_LIMIT:
        cvrptw.extract_solution()
        cvrptw.print_solution(save_to_file=True)
        cvrptw.plot_solution()
    else:
        print(f"求解失败，状态码: {status}")