#define main old_entry
#include "runtime.cpp"
#undef main
int main(){
    shapes::run(boot(false,""));
    return 0;
}
