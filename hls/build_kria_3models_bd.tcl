# =============================================================================
# Vivado Tcl Block Design script for AMD Kria KV260 (xck26-sfvc784-2LV-c)
# Integrates 3 hls4ml specialist pulse IPs into a SINGLE PYNQ overlay:
#   - model_regular_0   <-> axi_dma_regular   (HP0)
#   - model_pileup_0    <-> axi_dma_pileup    (HP1)
#   - model_saturated_0 <-> axi_dma_saturated (HP2)
#
# Usage:
#   vivado -mode batch -source hls/build_kria_3models_bd.tcl
# =============================================================================

set script_dir   [file dirname [file normalize [info script]]]
set proj_name    "kria_pulse_3models"
set proj_dir     [file join $script_dir "vivado_proj" $proj_name]
set out_dir      [file join $script_dir "output"]
set hls_root     [file join $script_dir "hls_projects"]
set part_name    "xck26-sfvc784-2LV-c"

set ip_regular_dir   [file join $hls_root "model_regular"   "model_regular_prj"   "solution1" "impl" "ip"]
set ip_pileup_dir    [file join $hls_root "model_pileup"    "model_pileup_prj"    "solution1" "impl" "ip"]
set ip_saturated_dir [file join $hls_root "model_saturated" "model_saturated_prj" "solution1" "impl" "ip"]

foreach d [list $ip_regular_dir $ip_pileup_dir $ip_saturated_dir] {
    if {![file exists $d]} {
        puts "ERROR: Missing exported HLS IP directory: $d"
        puts "Run: python3 hls/synthesize_hls4ml.py --build"
        exit 1
    }
}

file mkdir $out_dir
create_project -force $proj_name $proj_dir -part $part_name

# Register the 3 hls4ml IP repositories
set_property ip_repo_paths [list $ip_regular_dir $ip_pileup_dir $ip_saturated_dir] [current_project]
update_ip_catalog -rebuild

# Create Block Design
create_bd_design "design_1"

# 1. Zynq UltraScale+ MPSoC PS configured for Kria KV260
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:* zynq_ultra_ps_e_0
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__USE__S_AXI_GP3 {1} \
    CONFIG.PSU__USE__S_AXI_GP4 {1} \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH {64} \
    CONFIG.PSU__SAXIGP3__DATA_WIDTH {64} \
    CONFIG.PSU__SAXIGP4__DATA_WIDTH {64} \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} \
] [get_bd_cells zynq_ultra_ps_e_0]

# Helper to find the first matching VLNV for an hls4ml IP
proc find_hls_vlnv {ip_base} {
    set matches [get_ipdefs -filter "NAME =~ *${ip_base}*"]
    if {[llength $matches] == 0} {
        puts "ERROR: Could not find IP definition matching *${ip_base}* in IP catalog."
        exit 1
    }
    return [lindex $matches 0]
}

# 2. Instantiate the 3 specialist hls4ml IPs
set vlnv_regular   [find_hls_vlnv "model_regular"]
set vlnv_pileup    [find_hls_vlnv "model_pileup"]
set vlnv_saturated [find_hls_vlnv "model_saturated"]

create_bd_cell -type ip -vlnv $vlnv_regular   model_regular_0
create_bd_cell -type ip -vlnv $vlnv_pileup    model_pileup_0
create_bd_cell -type ip -vlnv $vlnv_saturated model_saturated_0

# 3. Instantiate 3 dedicated AXI DMAs (one per specialist model)
foreach key {regular pileup saturated} {
    set dma_name "axi_dma_${key}"
    create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma:* $dma_name
    set_property -dict [list \
        CONFIG.c_include_sg {0} \
        CONFIG.c_sg_length_width {20} \
        CONFIG.c_m_axi_mm2s_data_width {32} \
        CONFIG.c_m_axi_s2mm_data_width {32} \
        CONFIG.c_m_axis_mm2s_tdata_width {32} \
        CONFIG.c_s_axis_s2mm_tdata_width {32} \
        CONFIG.c_include_mm2s {1} \
        CONFIG.c_include_s2mm {1} \
    ] [get_bd_cells $dma_name]
}

# 4. Wire AXI4-Stream data paths between each DMA and its specialist HLS IP
proc connect_dma_to_hls {dma_cell hls_cell} {
    set in_streams  [get_bd_intf_pins -of_objects [get_bd_cells $hls_cell] -filter {VLNV =~ "*axis*" && MODE == "Slave"}]
    set out_streams [get_bd_intf_pins -of_objects [get_bd_cells $hls_cell] -filter {VLNV =~ "*axis*" && MODE == "Master"}]

    if {[llength $in_streams] > 0} {
        connect_bd_intf_net [get_bd_intf_pins "${dma_cell}/M_AXIS_MM2S"] [lindex $in_streams 0]
    }
    if {[llength $out_streams] > 0} {
        connect_bd_intf_net [lindex $out_streams 0] [get_bd_intf_pins "${dma_cell}/S_AXIS_S2MM"]
    }
}

connect_dma_to_hls axi_dma_regular   model_regular_0
connect_dma_to_hls axi_dma_pileup    model_pileup_0
connect_dma_to_hls axi_dma_saturated model_saturated_0

# 5. Auto-connect AXI-Lite control ports (DMAs + HLS IPs) to PS M_AXI_HPM0_FPD
foreach intf [list \
    axi_dma_regular/S_AXI_LITE \
    axi_dma_pileup/S_AXI_LITE \
    axi_dma_saturated/S_AXI_LITE \
] {
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config { \
        Clk_master {/zynq_ultra_ps_e_0/pl_clk0 (100 MHz)} \
        Clk_slave {Auto} \
        Clk_xbar {Auto} \
        Master {/zynq_ultra_ps_e_0/M_AXI_HPM0_FPD} \
        Slave "/${intf}" \
        ddr_seg {Auto} \
        intc_ip {New AXI Interconnect} \
        master_apm {0} \
    } [get_bd_intf_pins $intf]
}

foreach hls_cell {model_regular_0 model_pileup_0 model_saturated_0} {
    set ctrl_pins [get_bd_intf_pins -of_objects [get_bd_cells $hls_cell] -filter {VLNV =~ "*aximm*" && MODE == "Slave"}]
    foreach pin $ctrl_pins {
        apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config { \
            Clk_master {/zynq_ultra_ps_e_0/pl_clk0 (100 MHz)} \
            Clk_slave {Auto} \
            Clk_xbar {Auto} \
            Master {/zynq_ultra_ps_e_0/M_AXI_HPM0_FPD} \
            Slave "$pin" \
            ddr_seg {Auto} \
            intc_ip {Auto} \
            master_apm {0} \
        } $pin
    }
}

# 6. Connect each DMA (MM2S + S2MM) via a dedicated 2-to-1 AXI SmartConnect to HP0, HP1, HP2
set rst_cells [get_bd_cells -filter {VLNV =~ "*proc_sys_reset*"}]
if {[llength $rst_cells] == 0} {
    create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:* rst_ps8_0_100M
    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins rst_ps8_0_100M/slowest_sync_clk]
    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] [get_bd_pins rst_ps8_0_100M/ext_reset_in]
    set rst_cell [get_bd_cells rst_ps8_0_100M]
} else {
    set rst_cell [lindex $rst_cells 0]
}
set rst_pin [get_bd_pins "${rst_cell}/peripheral_aresetn"]

array set hp_map {
    regular   {S_AXI_HP0_FPD saxihp0_fpd_aclk}
    pileup    {S_AXI_HP1_FPD saxihp1_fpd_aclk}
    saturated {S_AXI_HP2_FPD saxihp2_fpd_aclk}
}

foreach key {regular pileup saturated} {
    set hp_port [lindex $hp_map($key) 0]
    set hp_clk  [lindex $hp_map($key) 1]
    set smc_name "axi_smc_${key}"
    set dma_name "axi_dma_${key}"

    create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:* $smc_name
    set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] [get_bd_cells $smc_name]

    connect_bd_intf_net [get_bd_intf_pins "${dma_name}/M_AXI_MM2S"] [get_bd_intf_pins "${smc_name}/S00_AXI"]
    connect_bd_intf_net [get_bd_intf_pins "${dma_name}/M_AXI_S2MM"] [get_bd_intf_pins "${smc_name}/S01_AXI"]
    connect_bd_intf_net [get_bd_intf_pins "${smc_name}/M00_AXI"]    [get_bd_intf_pins "zynq_ultra_ps_e_0/${hp_port}"]

    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins "${smc_name}/aclk"]
    connect_bd_net $rst_pin                                [get_bd_pins "${smc_name}/aresetn"]
    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins "zynq_ultra_ps_e_0/${hp_clk}"]
    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins "${dma_name}/m_axi_mm2s_aclk"]
    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins "${dma_name}/m_axi_s2mm_aclk"]
}

# Connect HLS clock (ap_clk) and active-low reset (ap_rst_n) pins to pl_clk0 and proc_sys_reset
foreach hls_cell {model_regular_0 model_pileup_0 model_saturated_0} {
    set clk_pins [get_bd_pins -of_objects [get_bd_cells $hls_cell] -filter {TYPE == clk}]
    foreach cpin $clk_pins {
        if {[llength [get_bd_nets -of_objects $cpin]] == 0} {
            connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] $cpin
        }
    }
    set rpins [get_bd_pins -of_objects [get_bd_cells $hls_cell] -filter {TYPE == rst}]
    foreach rpin $rpins {
        if {[llength [get_bd_nets -of_objects $rpin]] == 0} {
            connect_bd_net $rst_pin $rpin
        }
    }
}

assign_bd_address
validate_bd_design
save_bd_design

# Export standalone Block Design Tcl for reproducibility / KalEdge inspection
write_bd_tcl -force [file join $out_dir "design_1_exported.tcl"]

# 7. Generate HDL wrapper, synthesize, implement, and write bitstream
set bd_file [get_files design_1.bd]
make_wrapper -files $bd_file -top
set wrapper_file [file join $proj_dir "${proj_name}.gen" "sources_1" "bd" "design_1" "hdl" "design_1_wrapper.v"]
add_files -norecurse $wrapper_file
set_property top design_1_wrapper [current_fileset]
update_compile_order -fileset sources_1

if {[info exists ::env(SKIP_BITSTREAM)] && $::env(SKIP_BITSTREAM) == "1"} {
    puts "SKIP_BITSTREAM=1 set: Block Design validated and saved without running impl_1."
    exit 0
}

launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1

# 8. Export .bit and .hwh pair for PYNQ on Kria KV260
set bit_src [file join $proj_dir "${proj_name}.runs" "impl_1" "design_1_wrapper.bit"]
set hwh_src [file join $proj_dir "${proj_name}.gen" "sources_1" "bd" "design_1" "hw_handoff" "design_1.hwh"]

file copy -force $bit_src [file join $out_dir "pulse_3models.bit"]
file copy -force $hwh_src [file join $out_dir "pulse_3models.hwh"]

puts "====================================================================="
puts "SUCCESS! Exported PYNQ overlay files for AMD Kria KV260:"
puts "  [file join $out_dir pulse_3models.bit]"
puts "  [file join $out_dir pulse_3models.hwh]"
puts "====================================================================="
exit 0

