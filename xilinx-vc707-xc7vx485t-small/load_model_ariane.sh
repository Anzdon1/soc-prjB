make esplink
# query
./socgen/esp/esplink --load -i ./data_ariane/query_w_t.bin      -a 0xB0000000  # 64 KB = 128 * 128 * 32bit
./socgen/esp/esplink --load -i ./data_ariane/query_b.bin        -a 0xB0010000  # +0x10000 = 512 B

# key
./socgen/esp/esplink --load -i ./data_ariane/key_w_t.bin        -a 0xB0010200  # +0x200
./socgen/esp/esplink --load -i ./data_ariane/key_b.bin          -a 0xB0020200  # +0x10000

# value
./socgen/esp/esplink --load -i ./data_ariane/value_w_t.bin      -a 0xB0020400  # +0x200
./socgen/esp/esplink --load -i ./data_ariane/value_b.bin        -a 0xB0030400  # +0x10000

# dense
./socgen/esp/esplink --load -i ./data_ariane/dense_w_t.bin      -a 0xB0030600  # +0x200
./socgen/esp/esplink --load -i ./data_ariane/dense_b.bin        -a 0xB0040600  # +0x10000

# ffn1
./socgen/esp/esplink --load -i ./data_ariane/ffn1_w_t.bin       -a 0xB0040800  # +0x200 128 * 512 * 32bit
./socgen/esp/esplink --load -i ./data_ariane/ffn1_b.bin         -a 0xB0080800  # +0x40000

# ffn2
./socgen/esp/esplink --load -i ./data_ariane/ffn2_w_t.bin       -a 0xB0081000  # +0x800
./socgen/esp/esplink --load -i ./data_ariane/ffn2_b.bin         -a 0xB00C1000  # +0x40000

# pooler
./socgen/esp/esplink --load -i ./data_ariane/pooler_w_t.bin     -a 0xB00C1800  # +0x800
./socgen/esp/esplink --load -i ./data_ariane/pooler_b.bin       -a 0xB00D1800  # +0x10000

# classifier
./socgen/esp/esplink --load -i ./data_ariane/classifier_w_t.bin -a 0xB00D1A00  # +0x200
./socgen/esp/esplink --load -i ./data_ariane/classifier_b.bin   -a 0xB00D1E00  # +0x400

./socgen/esp/esplink --load -i ./data_ariane/love.bin           -a 0xB00D1E08   # 32*128*4 0x4000 bytes
./socgen/esp/esplink --load -i ./data_ariane/happy.bin          -a 0xB00D5E08
./socgen/esp/esplink --load -i ./data_ariane/great.bin          -a 0xB00D9E08
./socgen/esp/esplink --load -i ./data_ariane/thoughtful.bin     -a 0xB00DDE08
./socgen/esp/esplink --load -i ./data_ariane/confident.bin      -a 0xB00E1E08
./socgen/esp/esplink --load -i ./data_ariane/slow.bin           -a 0xB00E5E08
./socgen/esp/esplink --load -i ./data_ariane/boring.bin         -a 0xB00E9E08
./socgen/esp/esplink --load -i ./data_ariane/noisy.bin          -a 0xB00EDE08
./socgen/esp/esplink --load -i ./data_ariane/cringe.bin         -a 0xB00F1E08
./socgen/esp/esplink --load -i ./data_ariane/hollow.bin         -a 0xB00F5E08
