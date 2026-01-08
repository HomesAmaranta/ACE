# cuda11
# nohup bash pipe_dual.sh Arts > pipe_dual_arts.log 2>&1 &
# sleep 5
# nohup bash pipe_ft.sh Arts > pipe_ft_arts.log 2>&1 &

# sleep 5
cuda9
# nohup bash pipe_dual.sh Toys > pipe_dual_toys.log 2>&1 &
sleep 5
cuda8
nohup bash pipe_ft.sh Toys > pipe_ft_toys.log 2>&1 &

# sleep 5
# cuda7
# nohup bash pipe_dual.sh Video_Games > pipe_dual_video.log 2>&1 &
# sleep 5
# cuda6
# nohup bash pipe_ft.sh Video_Games > pipe_ft_video.log 2>&1 &

# sleep 5
cuda7
nohup bash pipe_dual.sh Beauty > pipe_dual_beauty.log 2>&1 &
sleep 5
cuda6
nohup bash pipe_ft.sh Beauty > pipe_ft_beauty.log 2>&1 &

# cuda5
# nohup bash pipe_dual.sh Office_Products > pipe_dual_office.log 2>&1 &
# cuda4
# nohup bash pipe_ft.sh Office_Products > pipe_ft_office.log 2>&1 &