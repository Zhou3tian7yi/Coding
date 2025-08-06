import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, peak_prominences
import os
import matplotlib.cm as cm
import matplotlib.colors as colors

'''
今后规定的数据存储格式：
0SpecType_1material_2pointNum_3temp_4mag_5exci_6power_7grating_8slit11oum120-130_9acq120sx2_10center320cm-1_11geoXX_12halfDegree_13time.txt

spec_type = 0, 1, 2; PL, Raman, eV
sort_key = 0, 1, 2, 3; T, M, angle, power

xlabel = ["Wavelength (nm)", "Raman Shift (cm$^{-1}$)", "Energy (eV)"]
ylabel = ['Temperature (K)', 'Magnetic Field (T)', 'Angle (Degree)', 'Power (mW)']

'''

# 定义洛伦兹函数(不加y_0)
def lorentz(x, w, A, x_c):
    y = 2*A/np.pi*w/(4*(x-x_c)**2+w**2)
    return y

# 定义高斯函数(不加y_0)
def Guassian(x, w, A, x_c):
    y = A/w/np.sqrt(np.pi/2)*np.exp(-2*((x - x_c) ** 2) / (w ** 2))
    return y
    
# 定义法诺函数(不加y_0)
def fano(x, w, x_c, y_c, q):
    y = y_c*(q+(x-x_c)/w)**2/(1+((x-x_c)/w)**2)
    return y

# 定义asymmetry double sigmoid函数(不包含y_0)
def asym2sig(x, x_c, y_c, w_1, w_2, w_3):
    y = y_c*1/(1+np.exp(-(x-x_c+w_1/2)/w_2))*(1-1/(1+np.exp(-(x-x_c-w_1/2)/w_3)))
    return y

# 找到最大值的索引
def find_peak_position(x, y):
    max_index = np.argmax(y)
    return x[max_index]

# 扣除背景噪声
def BK_correction(data, BK_data):
    return np.array(data)-np.array(BK_data)

# 确定关心的绘图范围
def find_plot_region(peak_center, peak_width, data):
    min_index=np.where(np.min(np.abs(peak_center-peak_width-data))==np.abs(peak_center-peak_width-data))[0][0]
    max_index=np.where(np.min(np.abs(peak_center+peak_width-data))==np.abs(peak_center+peak_width-data))[0][0]
    return min_index, max_index

# 保存绘图函数
def fig_save(save_dir, save_name, save_dpi):
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, save_name + '.png'),dpi=save_dpi, bbox_inches='tight')
#    plt.savefig(os.path.join(save_dir, save_name + '.pdf'), bbox_inches='tight')
#    plt.close()

# 绘制Lorentz拟合图函数
def fit_fig_plot(x, y, popt, fig_title, spec_type):
    xlabel = ["Wavelength (nm)", "Raman Shift (cm$^{-1}$)", "Energy (eV)"]
    
    xx = np.linspace(np.min(x), np.max(x), 1000)
    
    fitted_y = popt[0] + sum(lorentz(xx, popt[i + 1], popt[i + 2], popt[i + 3]) for i in range(0, len(popt)-1, 3))
    plt.figure()
    scatter_size = 20
    plt.scatter(x, y, s=scatter_size, label='Original Data')
    plt.plot(xx, fitted_y, 'r-', label='Final Lorentz Fit')
    for i in range(0, len(popt)-1, 3):
        plt.plot(xx, popt[0] + lorentz(xx, popt[i + 1], popt[i + 2], popt[i + 3]), color='green', label='Lorentz Fit '+str(int(i/3+1)))

    plt.xlabel(xlabel[spec_type])
    plt.ylabel("Intensity (Counts)")
    plt.title(fig_title)
    plt.legend()
    # plt.show()

# 定义多峰拟合函数
def multi_peak_fit(x, y, y_noise, threshold1):

    nPeak = 0
    remaining_y = y.copy()
    peak_positions = []
    noise = np.mean(y_noise) + (np.max(y_noise)-np.min(y_noise))/2
    SNR_last = 0
    p_bound = ([0], [2000])
    p_bound_add = ([0.1, 0], [100, 50000000])

    while True:

        nPeak += 1
        p_bound = (p_bound[0] + p_bound_add[0], p_bound[1] + p_bound_add[1])
        print(nPeak)
        peak_position = find_peak_position(x, remaining_y)
        peak_positions.append(peak_position)

        if nPeak == 1:
            p_0 = [5, 10, 20000]
        else:
            print(popt)
            p_0 = popt.tolist() + [10, 20000]

        print(p_0)
        popt, _ = curve_fit(lambda x, y_0, *params: y_0 + sum(lorentz(x, params[2*i], params[2*i + 1], peak_positions[i]) for i in range(nPeak)), x, y, p0=p_0, bounds=p_bound)
        peak_fit_curve = popt[0] + sum(lorentz(x, popt[2*i + 1], popt[2*i + 2], peak_positions[i]) for i in range(nPeak))

        # plt.plot(x, y, 'b-', label='Original Data')
        # plt.plot(x, peak_fit_curve, label = 'peak_fit'+str(nPeak))

        remaining_y = y - peak_fit_curve
        # plt.plot(x, remaining_y, label='remaining_y'+str(nPeak))

        print(popt)
        print(peak_positions)
        
        SNR1 = 1000*np.max(remaining_y)/np.max(y)/noise
        # SNR2 = abs((np.max(remaining_y)-np.mean(remaining_y))-(np.max(remaining_y)-np.min(remaining_y))/2)/np.max(y)
        print(SNR1)
        # print(SNR2)
        # threshold2 = 2
        if nPeak >=3 and SNR1 > SNR_last:
            break
        if SNR1 < threshold1:# and SNR2 < threshold2:
            print('have break')
            break
        SNR_last = SNR1
        
    fit_params = ([popt[2*i + 1], popt[2*i + 2], peak_positions[i]] for i in range(nPeak))
    fit_params = [popt[0]] + [param for sublist in fit_params for param in sublist]

    p_bound = ([0], [2000])
    for i in range(nPeak):
        p_bound = (p_bound[0] + p_bound_add[0] + [peak_positions[i] - 50], p_bound[1] + p_bound_add[1] + [peak_positions[i] + 50])


    #最终拟合，释放所有参数
    final_popt, final_cov = curve_fit(lambda x, y_0, *params: y_0 + sum(lorentz(x, params[3*i], params[3*i + 1], params[3*i + 2]) for i in range(nPeak)), x, y, p0=fit_params, bounds=p_bound)
    print(final_popt)

    return nPeak, final_popt, final_cov
    
# 找到基线函数
def find_baseline(data):
    x = data[:, 0]
    y = data[:, 1]
    popt, _ = curve_fit(lambda x, y_0: y_0, x, y, p0=50, bounds=([0], [10000]))
    return np.array(y) - popt
    
# nm和eV的转换函数
def nm_eV(x):
    return 1240/np.array(x)
    
def plot_stacking(spec_type, data, x_extent, y_extent, sort_key, legend_xlim = 1, ylim_min = 0, ylim_max = None, offset = 100, title = "Stacking", cmap = None):
    xlabel = ["Wavelength (nm)", "Raman Shift (cm$^{-1}$)", "Energy (eV)"]
    ylabel_unint = [' K', ' T', '$\degree$', ' mW']
    num_lines = len(y_extent)
    if cmap:
        colors = plt.colormaps.get_cmap(cmap)
    else:
        colors = None
    plt.figure(figsize=(6, 6))  # 创建新的 figure
    for i in range(num_lines):
        y = data[i, :] + i * offset
        color = colors(i/num_lines) if colors else None
        ylabel = str(y_extent[i]) + ylabel_unint[sort_key]
        plt.plot(x_extent, y, label = ylabel, color = color)
    plt.xlabel(xlabel[spec_type], fontsize = 12)
    if ylim_max != None:
        plt.ylim(ylim_min, ylim_max)
    plt.xlim(min(x)-2, max(x)+2)
    plt.ylabel("Intensity (Counts)", fontsize = 12)
    plt.title(title, fontsize = 14)  # 设置图表标题
    plt.legend(loc='best', reverse=True, bbox_to_anchor=(1, legend_xlim), frameon=False)
    # xmin, xmax, ymin, ymax = plt.axis()
    # plt.text(xmax + 0.1 * (xmax - xmin), ymax - 0.1 * (ymax - ymin), 'Some additional information', ha='center', va='center')

def plot_mapping(spec_type, data, x_extent, y_extent, sort_key, title = "Mapping", cmap = 'magma', colorbar_label = "Intensity (Counts)"):
    """
    绘制二维 mapping 图
    :param data: 二维数据
    :param xlabel: X 轴标签
    :param ylabel: Y 轴标签
    :param title: 图表标题
    :param cmap: 颜色映射
    :param colorbar_label: 颜色条标签
    """
    xlabel = ["Wavelength (nm)", "Raman Shift (cm$^{-1}$)", "Energy (eV)"]
    ylabel = ['Temperature (K)', 'Magnetic Field (T)', 'Angle (Degree)', 'Power (mW)']
    plt.figure()  # 创建新的 figure
    plt.pcolor(x_extent, y_extent, data, cmap=cmap)
    # plt.imshow(data, extent=[x_extent[0], x_extent[1], y_extent[0], y_extent[1]], cmap=cmap, aspect='auto', origin='lower')
    plt.xlabel(xlabel[spec_type], fontsize = 12)
    plt.ylabel(ylabel[sort_key], fontsize = 12)
    plt.title(title, fontsize = 14)  # 设置图表标题
    colorbar = plt.colorbar()  # 添加颜色条
    colorbar.set_label(colorbar_label, fontsize = 12)  # 设置颜色条标签
    # plt.show()  # 显示图表
    
def data_2d_generate(directory, center, c_range, sort_key, data_delimiter = ' ', BK_delimiter = ' ', BK_directory = None, file_type = '.txt'):

    Files = os.listdir(directory)
    txt_files = [file for file in Files if file.endswith(file_type)]
    BK_yes = 0
    
    if BK_directory:
        BK_yes = 1
        BK_data = np.loadtxt(BK_directory, delimiter = BK_delimiter)
        
    data_list = []
    T_M_angle_p_list = [[] for _ in range(4)]
    
    for files in txt_files:
        namelist = files.split('_')
        '''
        temperature = int(namelist[3].split('p')[-1])
        MField = float(namelist[4].split('g')[-1])
        angle = int(namelist[12].split('e')[-1])
        power = int(namelist[6].split('r')[-1])
        
        '''
        
        temperature = int(namelist[6].split('K')[0])
        angle = int(namelist[3].split('W')[-1])
        power = int(namelist[9].split('u')[0])
        
        full_path = directory+'/'+files
        data = np.loadtxt(full_path, delimiter = data_delimiter)

        x = data[:, 0]
        map_min_index, map_max_index = find_plot_region(center, c_range, x)
        
        if BK_yes:
            y = BK_correction(data[map_min_index:map_max_index, 1], BK_data[map_min_index:map_max_index, 1])
        else:
            y = np.array(data[map_min_index:map_max_index, 1]) - np.min(data[map_min_index:map_max_index, 1])
            
        data_list.append(y)
        T_M_angle_p_list[0].append(temperature)
#        T_M_angle_p_list[1].append(MField)
        T_M_angle_p_list[2].append(angle)
        T_M_angle_p_list[3].append(power)

    sorted_indices = np.argsort(T_M_angle_p_list[sort_key])
    T_M_angle_p_list[sort_key] =  np.array(T_M_angle_p_list[sort_key])[sorted_indices]

    data_list = np.array(data_list)[sorted_indices]

    return x[map_min_index:map_max_index], T_M_angle_p_list[sort_key], data_list
    
    
# fitting

def insert_in_sorted_list(lst, value):
    for i in range(len(lst)):
        if lst[i] >= value:
            lst.insert(i, value)
            return i, lst
    lst.append(value)
    return i, lst

# plot_fitting version-1

'''
def plot_fitting(x, data, peak_positions, peak_num = 1):

    num_lines = len(data)
    
    param_num = 4
    fit_params = [[[] for i in range(param_num)] for j in range(peak_num)] # this 4 stands for w, A, x_c, y_c
    fit_err = [[[] for i in range(param_num)] for j in range(peak_num)] # this 4 stands for w_err, A_err, x_c_err, y_c_err
    
    p_guess = [5]
    p_bound = ([-100], [2000])
    p_bound_add = ([0.01, 0], [20, 10000000])
    
    for i in range(peak_num):
        p_guess += [2, 100, peak_positions[i]]
        p_bound = (p_bound[0] + p_bound_add[0] + [peak_positions[i] - 50], p_bound[1] + p_bound_add[1] + [peak_positions[i] + 50])

    for i in range(num_lines):
        y = data[i, :]
        popt, pcov = curve_fit(lambda x, y_0, *params: y_0 + sum(my.lorentz(x, params[3*l], params[3*l + 1], params[3*l + 2]) for l in range(peak_num)), x, y, p0=p_guess, bounds=p_bound)
        pcov_diag = np.sqrt(np.diag(pcov))
        
        for j in range(peak_num):
            for k in range(param_num-1):
                fit_params[j][k].append(popt[(param_num-1)*j+1+k]) # w-0, A-1, x_c-2
                fit_err[j][k].append(pcov_diag[(param_num-1)*j+1+k]) # w-0, A-1, x_c-2
                
            fit_params[j][param_num-1].append(2*fit_params[j][1][-1]/np.pi/fit_params[j][0][-1]) # y_c-3
            y_c_err_tmp=np.sqrt((2*fit_err[j][1][-1]/np.pi/fit_params[j][0][-1])**2+(-2*fit_params[j][1][-1]*fit_err[j][0][-1]/np.pi/fit_params[j][0][-1]**2)**2+2*pcov[(param_num-1)*j+1][(param_num-1)*j+2]*(2/np.pi/fit_params[j][0][-1])*(-2*fit_params[j][1][-1]/np.pi/fit_params[j][0][-1]**2)) # y_c_err-3
            fit_err[j][param_num-1].append(y_c_err_tmp)

        fit_fig_plot(x, y, popt, str(i))

    return fit_params, fit_err # 0 w, 1 A, 2 x_c, 3 y_c
'''
#plot_fitting version-2

def plot_fitting(x, data, peak_positions, peak_num=1):
    num_lines = len(data)
    param_num = 4

    # 初始化 fit_params 和 fit_err
    fit_params = [[[] for _ in range(param_num)] for _ in range(peak_num)]
    fit_err = [[[] for _ in range(param_num)] for _ in range(peak_num)]
    
    # 初始化猜测值和边界
    p_guess = [5]
    p_bound = ([-100], [2000])
    p_bound_add = ([0.01, 2], [20, 10000000])
    
    for i in range(peak_num):
        p_guess += [2, 100, peak_positions[i]]
        p_bound = (p_bound[0] + p_bound_add[0] + [peak_positions[i] - 30], p_bound[1] + p_bound_add[1] + [peak_positions[i] + 30])

    for i in range(num_lines):
        y = data[i, :]
        
        # 拟合数据
        def combined_lorentz(x, y_0, *params):
            return y_0 + sum(lorentz(x, params[3*l], params[3*l+1], params[3*l+2]) for l in range(peak_num))

        popt, pcov = curve_fit(combined_lorentz, x, y, p0=p_guess, bounds=p_bound)
        pcov_diag = np.sqrt(np.diag(pcov))

        # 存储拟合信息和误差
        peaks_info = [
            (
                popt[3*j+2],  # x_c
                popt[3*j:3*j+3],  # params
                pcov_diag[3*j:3*j+3],  # err
                2 * popt[3*j+1] / np.pi / popt[3*j],  # y_c 的计算
                np.sqrt(
                    (2 * pcov_diag[3*j+1] / np.pi / popt[3*j]) ** 2 +  # y_c_err 的计算
                    (-2 * popt[3*j+1] * pcov_diag[3*j] / np.pi / popt[3*j] ** 2) ** 2 +
                    2 * pcov[3*j, 3*j+1] * (2 / np.pi / popt[3*j]) * (-2 * popt[3*j+1] / np.pi / popt[3*j] ** 2)
                )
            ) for j in range(peak_num)
        ]

        # 按照 x_c 进行排序
        peaks_info.sort(key=lambda p: p[0])
        
        # 更新 fit_params 和 fit_err
        for j, (_, params, err, y_c, y_c_err) in enumerate(peaks_info):
            for k in range(param_num-1):
                fit_params[j][k].append(params[k])
                fit_err[j][k].append(err[k])
            fit_params[j][param_num-1].append(y_c)
            fit_err[j][param_num-1].append(y_c_err)

        # 绘图
        my.fit_fig_plot(x, y, popt, str(i))

    return fit_params, fit_err

def fit_err_plot(spec_type, sort_key, fit_type, center_wavenumber, x_extent, params, err, fig_title = 'Fitting parameters'):
    
    spec_label = ["nm", "cm$^{-1}$", "eV"]
    spec_label_unit = ['peak', 'mode', 'peak']
    xlabel = ['Temperature (K)', 'Magnetic Field (T)', 'Angle (degree)', 'Power (mW)']
    ylabel = ['FWHM', 'area', 'Position', 'Intensity']
    ylabel_unit = [f'({spec_label[spec_type]})', '', f'({spec_label[spec_type]})', '(Counts)']
    plt.figure()
    plt.errorbar(x_extent, params, yerr = err, fmt = 'o-',capsize = 5, label='Lorentz fit '+ylabel[fit_type])
    
    plt.xlabel(xlabel[sort_key])
    plt.ylabel(f'{ylabel[fit_type]} of {center_wavenumber} {spec_label[spec_type]} {spec_label_unit[spec_type]} {ylabel_unit[fit_type]}')
    plt.title(fig_title)
    plt.legend()
    
#def label_generate(spec_type, sort_key, fit_type):
#
#    spec_lable = ["nm peak", "cm$^{-1}$ mode", "eV peak"]
#    xlabel_ele = ['Temperature (K)', 'Magnetic Field (T)', 'Angle (degree)', 'Power (mW)']
#    ylabel_ele = ['FWHM', 'area', 'Position', 'Intensity']
#
#    xlabel = xlabel_ele[sort_key]
#    ylabel =
#    fig_label =
#    title =
#
#    return xlabel, ylabel, fig_label, title

# normalization

def normalize_list(data):
    # 将列表转换为 numpy 数组
    data = np.array(data)
    
    # 计算最小值和最大值
    min_val = np.min(data)
    max_val = np.max(data)
    
    # 防止除以零
    if max_val - min_val == 0:
        raise ValueError("最大值和最小值相等，无法归一化")
    
    # 归一化
    normalized_data = (data - min_val) / (max_val - min_val)
    
    return normalized_data.tolist()
    
# 转角plot
def plot_polar(spec_type, fit_type, center_wavenumber, x, y, y_err, point_num, geometry, color = (0.12, 0.47, 0.71)):
    spec_label = ["nm", "cm$^{-1}$", "eV"]
    spec_label_unit = ['peak', 'mode', 'peak']
    ylabel = ['FWHM', 'area', 'Position', 'Intensity']
    ylabel_unit = [f'({spec_label[spec_type]})', '', f'({spec_label[spec_type]})', '(Counts)']
    x_radians = np.deg2rad(x)
    # plt.figure()
    ax = plt.subplot(111, polar=True)  # 创建极坐标子图
    ax.plot(x_radians, y)
    ax.errorbar(x_radians, y, yerr = y_err, fmt='o-', capsize=5, label = f'Point{point_num} {geometry}', color=color)

    # 设置刻度标签并倾斜
    # ax.set_yticks(np.linspace(344, 348, 5))  # 设置刻度位置
    # ax.set_yticklabels(np.linspace(0, 800, 5))  # 设置刻度标签并倾斜
    ax.set_xlim(0, np.pi)

    # plt.xlabel('Angle (Degree)', labelpad=20)
    # plt.ylabel(, labelpad=10)
    plt.title(f'Lorentz fit {ylabel[fit_type]} of {center_wavenumber} {spec_label[spec_type]} {spec_label_unit[spec_type]}', pad=-25)
    plt.legend(loc='best', frameon=False, bbox_to_anchor=(1.1, 0.9))





    
    
    
    
