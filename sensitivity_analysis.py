import os
import gurobipy as gp
from gurobipy import GRB
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from multiprocessing import Pool, cpu_count
import pandas as pd
import copy

# 设置字体以支持中文
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class CVRPSensitivityAnalysis:
    def __init__(self, data_file, num_samples=20):
        """
        初始化敏感性分析
        
        参数:
            data_file: 数据文件路径
            num_samples: 抽样客户数量
        """
        self.data_file = data_file
        self.num_samples = num_samples
        self.dataset_name = os.path.splitext(os.path.basename(data_file))[0]
        
        # 读取完整数据
        self.read_full_data()
        
        # 分层抽样
        self.stratified_sampling()
        
        # 车辆配置列表：(车辆数, 容量)
        # 方案1: 2辆车500容量
        # 方案2: 5辆车200容量
        # 方案3: 10辆车100容量
        # 方案4: 20辆车50容量
        self.vehicle_configs = [
            {'num_vehicles': 2, 'capacity': 500, 'name': '2辆车_500容量'},
            {'num_vehicles': 5, 'capacity': 200, 'name': '5辆车_200容量'},
            {'num_vehicles': 10, 'capacity': 100, 'name': '10辆车_100容量'},
            {'num_vehicles': 20, 'capacity': 50, 'name': '20辆车_50容量'}
        ]
        
        # DEMAND固定为100%
        self.demand_ratio = 1.0
        
        # 结果存储
        self.results = {}
    
    def read_full_data(self):
        """读取完整的Solomon格式数据文件"""
        print(f"正在读取数据文件: {self.data_file}")
        with open(self.data_file, 'r') as f:
            lines = f.readlines()
        
        self.full_coordinates = {}
        self.full_demand = {}
        
        for line in lines:
            line = line.strip()
            
            # 跳过空行和注释
            if not line or line.startswith('C') or line.startswith('VEHICLE') or \
               line.startswith('NUMBER') or line.startswith('CUSTOMER') or line.startswith('CUST NO.'):
                continue
            
            # 读取车辆信息
            if line.replace(' ', '').isdigit() and len(line.split()) == 2:
                parts = line.split()
                if len(parts) == 2:
                    self.original_num_vehicles = int(parts[0])
                    self.capacity = int(parts[1])
                continue
            
            # 解析客户数据
            parts = line.split()
            if len(parts) >= 4:
                try:
                    cust_id = int(parts[0])
                    x = float(parts[1])
                    y = float(parts[2])
                    demand_val = float(parts[3])
                    
                    self.full_coordinates[cust_id] = (x, y)
                    self.full_demand[cust_id] = demand_val
                except:
                    continue
        
        # 分离仓库和客户
        self.depot_coord = self.full_coordinates[0]
        self.all_customers = [i for i in self.full_coordinates.keys() if i != 0]
        
        print(f"成功读取 {len(self.all_customers)} 个客户数据")
        print(f"原始车辆数: {self.original_num_vehicles}, 容量: {self.capacity}")
    
    def stratified_sampling(self):
        """分层抽样：按序号每5个客户中抽取1个"""
        print(f"\n开始分层抽样，目标抽取 {self.num_samples} 个客户...")
        
        # 按序号排序所有客户
        sorted_customers = sorted(self.all_customers)
        
        print(f"总客户数: {len(sorted_customers)}")
        
        # 计算抽样间隔
        sampling_interval = len(sorted_customers) // self.num_samples
        if sampling_interval == 0:
            sampling_interval = 1
        
        print(f"抽样间隔: 每{sampling_interval}个客户抽取1个")
        
        # 按间隔抽样
        self.sampled_customers = []
        for i in range(0, len(sorted_customers), sampling_interval):
            if len(self.sampled_customers) >= self.num_samples:
                break
            self.sampled_customers.append(sorted_customers[i])
        
        # 如果抽样数量不足，从末尾补充
        if len(self.sampled_customers) < self.num_samples:
            remaining = [c for c in sorted_customers if c not in self.sampled_customers]
            need_more = self.num_samples - len(self.sampled_customers)
            self.sampled_customers.extend(remaining[:need_more])
        
        self.sampled_customers.sort()
        
        print(f"\n成功抽样 {len(self.sampled_customers)} 个客户")
        print(f"客户ID: {self.sampled_customers[:10]}..." if len(self.sampled_customers) > 10 
              else f"客户ID: {self.sampled_customers}")
        
        # 计算抽样客户的需求统计
        sampled_demands = [self.full_demand[c] for c in self.sampled_customers]
        print(f"抽样客户需求统计: 平均={np.mean(sampled_demands):.2f}, "
              f"最小={min(sampled_demands):.2f}, 最大={max(sampled_demands):.2f}")
    
    def create_model_data(self, vehicle_config):
        """为给定的车辆配置创建模型数据"""
        model_data = {
            'dataset_name': f"{self.dataset_name}_{vehicle_config['name']}",
            'coordinates': {0: self.depot_coord},
            'demand': {},
            'num_vehicles': vehicle_config['num_vehicles'],
            'capacity': vehicle_config['capacity'],
            'config_name': vehicle_config['name']
        }
        
        # 添加抽样客户的坐标和需求（DEMAND固定为100%）
        for cust_id in self.sampled_customers:
            model_data['coordinates'][cust_id] = self.full_coordinates[cust_id]
            model_data['demand'][cust_id] = self.full_demand[cust_id] * self.demand_ratio
        
        return model_data
    
    def solve_single_scenario(self, scenario_data):
        """求解单个场景（用于并行计算）"""
        vehicle_config, model_data = scenario_data
        config_name = vehicle_config['name']
        
        print(f"\n{'='*60}")
        print(f"开始求解场景: {config_name}")
        print(f"{'='*60}")
        
        try:
            # 创建CVRP模型
            model = gp.Model(f"CVRP_{config_name.replace(' ', '_')}")
            
            # 准备节点
            D = [0]
            C = self.sampled_customers
            nodes = D + C
            K = list(range(model_data['num_vehicles']))
            
            # 建立节点ID到索引的映射
            node_to_idx = {node: idx for idx, node in enumerate(nodes)}
            
            # 计算距离矩阵
            n = len(nodes)
            T = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    if i != j:
                        x1, y1 = model_data['coordinates'][nodes[i]]
                        x2, y2 = model_data['coordinates'][nodes[j]]
                        T[i][j] = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            
            # 创建决策变量
            x = {}
            for i in nodes:
                for j in nodes:
                    for k in K:
                        if i != j:
                            x[i, j, k] = model.addVar(
                                vtype=GRB.BINARY,
                                name=f"x_{i}_{j}_{k}"
                            )
            
            # 目标函数：最小化总距离
            model.setObjective(
                gp.quicksum(T[node_to_idx[i]][node_to_idx[j]] * x[i, j, k]
                           for i in nodes
                           for j in nodes
                           for k in K
                           if i != j),
                GRB.MINIMIZE
            )
            
            # 约束1：每个客户必须被恰好一辆车访问
            for i in C:
                model.addConstr(
                    gp.quicksum(x[i, j, k]
                               for j in nodes
                               for k in K
                               if i != j) == 1,
                    name=f"visit_{i}"
                )
            
            # 约束2：流量守恒
            for k in K:
                for j in nodes:
                    in_flow = gp.quicksum(x[i, j, k] for i in nodes if i != j)
                    out_flow = gp.quicksum(x[j, i, k] for i in nodes if i != j)
                    model.addConstr(in_flow == out_flow, name=f"flow_{j}_{k}")
            
            # 约束3：每辆车从仓库出发并返回仓库
            for k in K:
                model.addConstr(
                    gp.quicksum(x[D[0], j, k] for j in C) <= 1,
                    name=f"start_{k}"
                )
                model.addConstr(
                    gp.quicksum(x[i, D[0], k] for i in C) <= 1,
                    name=f"end_{k}"
                )
            
            # 约束4：容量约束
            for k in K:
                model.addConstr(
                    gp.quicksum(model_data['demand'][i] * 
                               gp.quicksum(x[i, j, k] for j in nodes if i != j)
                               for i in C) <= model_data['capacity'],
                    name=f"capacity_{k}"
                )
            
            # 约束5：消除子回路（MTZ方法）
            u = {}
            for i in nodes:
                u[i] = model.addVar(vtype=GRB.CONTINUOUS, 
                                   lb=0, ub=len(nodes)-1,
                                   name=f"u_{i}")
            
            for i in C:
                for j in C:
                    if i != j:
                        for k in K:
                            if (i, j, k) in x:
                                model.addConstr(
                                    u[i] - u[j] + len(nodes) * x[i, j, k] 
                                    <= len(nodes) - 1,
                                    name=f"subtour_{i}_{j}_{k}"
                                )
            
            # 设置求解参数
            model.setParam('OutputFlag', 1)
            model.setParam('TimeLimit', 600)  # 600秒（10分钟）时间限制
            model.setParam('MIPGap', 0.05)
            model.setParam('Threads', 2)  # 每个场景使用2个线程
            
            # 求解
            model.optimize()
            
            # 提取结果
            result = {
                'config_name': config_name,
                'num_vehicles': vehicle_config['num_vehicles'],
                'capacity': vehicle_config['capacity'],
                'status': model.status,
                'objective': None,
                'runtime': model.Runtime if hasattr(model, 'Runtime') else None,
                'mip_gap': model.MIPGap if hasattr(model, 'MIPGap') else None,
                'num_routes': 0,
                'total_distance': 0,
                'total_demand': 0,
                'routes': {},
                'coordinates': model_data['coordinates'],
                'demand': model_data['demand']
            }
            
            if model.status == GRB.OPTIMAL or model.status == GRB.TIME_LIMIT:
                if hasattr(model, 'SolCount') and model.SolCount > 0:
                    result['objective'] = model.objVal
                    
                    # 提取路径
                    for k in K:
                        start_nodes = []
                        for j in C:
                            if (0, j, k) in x and x[0, j, k].X > 0.5:
                                start_nodes.append(j)
                        
                        if not start_nodes:
                            continue
                        
                        vehicle_routes = []
                        for start in start_nodes:
                            route = [0, start]
                            current = start
                            visited = set([0, start])
                            
                            while True:
                                next_node = None
                                for j in nodes:
                                    if (current != j and 
                                        (current, j, k) in x and
                                        j not in visited and
                                        x[current, j, k].X > 0.5):
                                        next_node = j
                                        break
                                
                                if next_node is None:
                                    if (current, 0, k) in x and x[current, 0, k].X > 0.5:
                                        route.append(0)
                                    break
                                
                                route.append(next_node)
                                visited.add(next_node)
                                current = next_node
                            
                            if len(route) > 2:
                                # 计算路径距离和需求
                                route_distance = sum(T[node_to_idx[route[i]]][node_to_idx[route[i+1]]] 
                                                   for i in range(len(route)-1))
                                route_demand = sum(model_data['demand'].get(route[i], 0) 
                                                 for i in range(len(route)) if route[i] != 0)
                                
                                vehicle_routes.append({
                                    'route': route,
                                    'distance': route_distance,
                                    'demand': route_demand
                                })
                                
                                result['total_distance'] += route_distance
                                result['total_demand'] += route_demand
                        
                        if vehicle_routes:
                            result['routes'][k] = vehicle_routes
                    
                    result['num_routes'] = len(result['routes'])
            
            print(f"\n场景 {config_name} 求解完成:")
            print(f"  状态: {result['status']}")
            print(f"  目标值: {result['objective']:.2f}" if result['objective'] else "  无解")
            print(f"  求解时间: {result['runtime']:.2f}秒" if result['runtime'] else "")
            print(f"  使用车辆数: {result['num_routes']}")
            
            return config_name, result
            
        except Exception as e:
            print(f"场景 {config_name} 求解失败: {str(e)}")
            return config_name, {
                'config_name': config_name,
                'num_vehicles': vehicle_config['num_vehicles'],
                'capacity': vehicle_config['capacity'],
                'status': 'ERROR',
                'error': str(e)
            }
    
    def run_parallel_analysis(self):
        """并行运行所有场景的分析"""
        print(f"\n{'='*60}")
        print(f"开始敏感性分析")
        print(f"数据集: {self.dataset_name}")
        print(f"客户数: {len(self.sampled_customers)}")
        print(f"DEMAND比例: 100%（固定）")
        print(f"车辆配置方案:")
        for config in self.vehicle_configs:
            print(f"  - {config['name']}")
        print(f"{'='*60}")
        
        # 准备场景数据
        scenarios = [(config, self.create_model_data(config)) 
                    for config in self.vehicle_configs]
        
        # 使用多进程并行求解
        print(f"\n使用 {min(len(scenarios), cpu_count())} 个进程并行求解...")
        
        # 注意：Gurobi在多进程环境中需要特殊处理
        # 这里我们顺序执行以避免license问题，但每个模型内部使用多线程
        for config, model_data in scenarios:
            config_name, result = self.solve_single_scenario((config, model_data))
            self.results[config_name] = result
        
        print(f"\n{'='*60}")
        print("所有场景求解完成！")
        print(f"{'='*60}")
    
    def generate_report(self):
        """生成分析报告"""
        if not os.path.exists('CVRP-Sensitivity'):
            os.makedirs('CVRP-Sensitivity')
        
        report_lines = []
        report_lines.append("="*80)
        report_lines.append("CVRP敏感性分析报告")
        report_lines.append("="*80)
        report_lines.append(f"\n数据集: {self.dataset_name}")
        report_lines.append(f"客户数量: {len(self.sampled_customers)}")
        report_lines.append(f"DEMAND比例: 100%（固定）")
        report_lines.append(f"\n抽样客户ID: {self.sampled_customers}")
        
        report_lines.append("\n" + "="*80)
        report_lines.append("各场景求解结果汇总")
        report_lines.append("="*80)
        
        # 创建结果表格
        summary_data = []
        for config_name in sorted(self.results.keys()):
            result = self.results[config_name]
            summary_data.append({
                '配置方案': config_name,
                '车辆数': result.get('num_vehicles', 0),
                '容量': result.get('capacity', 0),
                '求解状态': 'OPTIMAL' if result.get('status') == GRB.OPTIMAL else 
                           'TIME_LIMIT' if result.get('status') == GRB.TIME_LIMIT else 'FAILED',
                '目标值(总距离)': f"{result.get('objective', 0):.2f}",
                '使用车辆数': result.get('num_routes', 0),
                '总配送量': f"{result.get('total_demand', 0):.2f}",
                '求解时间(秒)': f"{result.get('runtime', 0):.2f}",
                'MIP Gap': f"{result.get('mip_gap', 0):.4f}" if result.get('mip_gap') else 'N/A'
            })
        
        df = pd.DataFrame(summary_data)
        report_lines.append("\n" + df.to_string(index=False))
        
        # 详细路径信息
        for config_name in sorted(self.results.keys()):
            result = self.results[config_name]
            if result.get('routes'):
                report_lines.append(f"\n\n{'='*80}")
                report_lines.append(f"场景详情: {config_name}")
                report_lines.append("="*80)
                
                for vehicle_id, vehicle_routes in result['routes'].items():
                    report_lines.append(f"\n车辆 {vehicle_id + 1}:")
                    for route_idx, route_info in enumerate(vehicle_routes):
                        route = route_info['route']
                        report_lines.append(f"  路径 {route_idx+1}: {' -> '.join(map(str, route))}")
                        report_lines.append(f"    距离: {route_info['distance']:.2f}")
                        report_lines.append(f"    载重: {route_info['demand']:.2f}")
        
        # 保存报告
        report_path = f"CVRP-Sensitivity/{self.dataset_name}_sensitivity_report.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))
        
        print(f"\n分析报告已保存到: {report_path}")
        
        # 同时打印到控制台
        print('\n'.join(report_lines[:50]))  # 打印前50行
    
    def plot_comparison(self):
        """绘制对比图表"""
        if not os.path.exists('CVRP-Sensitivity'):
            os.makedirs('CVRP-Sensitivity')
        
        # 准备数据
        config_names = sorted(self.results.keys())
        objectives = [self.results[cn].get('objective', 0) for cn in config_names]
        num_vehicles = [self.results[cn].get('num_routes', 0) for cn in config_names]
        runtimes = [self.results[cn].get('runtime', 0) for cn in config_names]
        capacities = [self.results[cn].get('capacity', 0) for cn in config_names]
        
        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 子图1: 目标值vs 配置方案
        ax1 = axes[0, 0]
        ax1.bar(range(len(config_names)), objectives, color='blue', alpha=0.7)
        ax1.set_xlabel('配置方案', fontsize=12)
        ax1.set_ylabel('总距离', fontsize=12)
        ax1.set_title('总距离 vs 车辆配置方案', fontsize=14, fontweight='bold')
        ax1.set_xticks(range(len(config_names)))
        ax1.set_xticklabels(config_names, rotation=45, ha='right')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # 子图2: 使用车辆数vs 配置方案
        ax2 = axes[0, 1]
        ax2.bar(range(len(config_names)), num_vehicles, color='green', alpha=0.7)
        ax2.set_xlabel('配置方案', fontsize=12)
        ax2.set_ylabel('使用车辆数', fontsize=12)
        ax2.set_title('实际使用车辆数 vs 配置方案', fontsize=14, fontweight='bold')
        ax2.set_xticks(range(len(config_names)))
        ax2.set_xticklabels(config_names, rotation=45, ha='right')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 子图3: 求解时间vs 配置方案
        ax3 = axes[1, 0]
        ax3.bar(range(len(config_names)), runtimes, color='red', alpha=0.7)
        ax3.set_xlabel('配置方案', fontsize=12)
        ax3.set_ylabel('求解时间(秒)', fontsize=12)
        ax3.set_title('求解时间 vs 配置方案', fontsize=14, fontweight='bold')
        ax3.set_xticks(range(len(config_names)))
        ax3.set_xticklabels(config_names, rotation=45, ha='right')
        ax3.grid(True, alpha=0.3, axis='y')
        
        # 子图4: 目标值vs 车辆容量关系
        ax4 = axes[1, 1]
        ax4.scatter(capacities, objectives, s=200, alpha=0.7, c=range(len(config_names)), cmap='viridis')
        for i, config_name in enumerate(config_names):
            ax4.annotate(config_name, (capacities[i], objectives[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=10)
        ax4.set_xlabel('车辆容量', fontsize=12)
        ax4.set_ylabel('总距离', fontsize=12)
        ax4.set_title('总距离 vs 车辆容量', fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存图表
        plot_path = f"CVRP-Sensitivity/{self.dataset_name}_vehicle_config_comparison.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"对比图表已保存到: {plot_path}")
        
        plt.show()
    
    def plot_routes_comparison(self):
        """绘制不同配置方案的路径对比图"""
        if not os.path.exists('CVRP-Sensitivity'):
            os.makedirs('CVRP-Sensitivity')
        
        # 只绘制有解的场景
        valid_results = {cn: res for cn, res in self.results.items() 
                        if res.get('routes')}
        
        if not valid_results:
            print("没有可绘制的路径")
            return
        
        n_scenarios = len(valid_results)
        fig, axes = plt.subplots(1, n_scenarios, figsize=(6*n_scenarios, 6))
        
        if n_scenarios == 1:
            axes = [axes]
        
        colors = cm.tab10(np.linspace(0, 1, 10))
        
        for idx, (config_name, result) in enumerate(sorted(valid_results.items())):
            ax = axes[idx]
            ax.set_title(f'{config_name}\n总距离: {result["objective"]:.2f}',
                        fontsize=12, fontweight='bold')
            
            coords = result['coordinates']
            
            # 绘制仓库
            depot_x, depot_y = coords[0]
            ax.scatter(depot_x, depot_y, c='red', s=300, marker='s', 
                      label='仓库', edgecolors='black', zorder=5)
            
            # 绘制客户点
            customer_coords = [(coords[c][0], coords[c][1]) 
                              for c in self.sampled_customers]
            customer_x = [c[0] for c in customer_coords]
            customer_y = [c[1] for c in customer_coords]
            ax.scatter(customer_x, customer_y, c='gray', s=80, 
                      alpha=0.5, edgecolors='black', zorder=4)
            
            # 绘制路径
            for vehicle_id, vehicle_routes in result['routes'].items():
                color = colors[vehicle_id % len(colors)]
                
                for route_info in vehicle_routes:
                    route = route_info['route']
                    route_x = [coords[node][0] for node in route]
                    route_y = [coords[node][1] for node in route]
                    
                    ax.plot(route_x, route_y, color=color, linewidth=2, 
                           alpha=0.7, label=f'车辆{vehicle_id+1}' 
                           if route_info == vehicle_routes[0] else "")
                    
                    ax.scatter(route_x, route_y, color=color, s=100, 
                             edgecolors='black', zorder=5)
            
            ax.set_xlabel('X坐标')
            ax.set_ylabel('Y坐标')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        
        plt.tight_layout()
        
        # 保存图表
        plot_path = f"CVRP-Sensitivity/{self.dataset_name}_routes_comparison.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"路径对比图已保存到: {plot_path}")
        
        plt.show()


# 主程序
if __name__ == "__main__":
    # 数据文件路径
    data_file = 'Solomon/c101.txt'
    
    if not os.path.exists(data_file):
        print(f"错误: 文件 {data_file} 不存在")
        exit(1)
    
    # 创建敏感性分析对象
    analysis = CVRPSensitivityAnalysis(
        data_file=data_file,
        num_samples=20      # 抽样20个客户
    )
    
    # 运行并行分析
    analysis.run_parallel_analysis()
    
    # 生成报告
    analysis.generate_report()
    
    # 绘制对比图
    analysis.plot_comparison()
    
    # 绘制路径对比图
    analysis.plot_routes_comparison()
    
    print("\n敏感性分析完成！")
