import os
import random


# def add_symbol_to_lines_builtin(lines, symbol):

#     new_lines = []


#     for line in lines:


#         new_lines.append(f"{symbol}{line}")


#     return new_lines


# def add_symbol_to_file_builtin(file_path, symbol):


#     with open(file_path, 'r') as file:


#         lines = file.readlines()


#     new_lines = add_symbol_to_lines_builtin(lines, symbol)


#     with open(file_path, 'w') as file:


#         file.writelines(new_lines)




# file_path = 'C:/Users/Administrator/Desktop/ultralytics-main/datasets/val2.txt'


# symbol = 'C:/Users/Administrator/Desktop/ultralytics-main/datasets/images'


# add_symbol_to_file_builtin(file_path, symbol)




# file_path = 'C:/Users/Administrator/Desktop/ultralytics-main/datasets/val.txt'

# output_file_path = 'C:/Users/Administrator/Desktop/ultralytics-main/datasets/val2.txt'




ff = open('C:/Users/Administrator/Desktop/ultralytics-main/datasets/test2.txt','w')  #打开一个文件，可写模式
with open('C:/Users/Administrator/Desktop/ultralytics-main/datasets/test.txt','r') as f:  #打开一个文件只读模式
    line = f.readlines()
    for line_list in line:
        line_new =line_list.replace('\n','')
        line_new=line_new+r'.jpg'+'\n'
        print(line_new)
        ff.write(line_new) #写入一个新文件中


